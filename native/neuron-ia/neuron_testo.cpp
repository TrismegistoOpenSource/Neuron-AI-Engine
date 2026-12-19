// SPDX-License-Identifier: MIT
// Modelli di testo: apertura con le opzioni di Neuron e generazione, con o senza decodifica veloce MTP.
// Usa la parte «common» dello stesso llama.cpp fissato: il ciclo speculativo è quello di examples/speculative-simple.
#include "neuron_ia.h"
#include "common.h"
#include "chat.h"
#include "sampling.h"
#include "speculative.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct ni_testo {
    common_params params;
    std::string grammatica;
    int limite_prompt = 0;
    common_init_result_ptr init;
    common_speculative_init_result_ptr spec_init; // nullo senza MTP
    llama_model * modello = nullptr;
    llama_context * ctx = nullptr;
    llama_token fine_chiamata = LLAMA_TOKEN_NULL;
    bool ckpt_tgt = false, ckpt_dft = false;
    mtmd_context * occhi = nullptr; // nullo senza Vision
    ~ni_testo() { if (occhi) mtmd_free(occhi); } // prima del modello, che è in `init`
};

static void err_testo(char * err, int n, const char * msg) {
    if (err && n > 0) snprintf(err, (size_t) n, "%s", msg);
}

// Il diario del motore: le ultime righe di llama.cpp, solo in memoria, per il riquadro «Log» di Neuron.
static std::mutex diario_mu;
static std::string diario;

extern "C" void ni_log_cattura(enum ggml_log_level livello, const char * testo, void *) {
    static thread_local bool tengo = false; // le righe «continua» seguono la sorte della riga che continuano
    if (livello != GGML_LOG_LEVEL_CONT) tengo = livello == GGML_LOG_LEVEL_INFO || livello == GGML_LOG_LEVEL_WARN || livello == GGML_LOG_LEVEL_ERROR;
    if (!tengo || !testo) return;
    std::lock_guard<std::mutex> g(diario_mu);
    diario += testo;
    if (diario.size() > 256 * 1024) {
        size_t da = diario.find('\n', diario.size() - 192 * 1024);
        diario.erase(0, da == std::string::npos ? diario.size() - 192 * 1024 : da + 1);
    }
}

static void annota(const std::string & riga) { ni_log_cattura(GGML_LOG_LEVEL_INFO, (riga + "\n").c_str(), nullptr); }

extern "C" int ni_log_leggi(char * out, int out_len) {
    if (!out || out_len < 1) return 0;
    std::lock_guard<std::mutex> g(diario_mu);
    size_t da = diario.size() > (size_t) out_len - 1 ? diario.size() - (out_len - 1) : 0;
    while (da < diario.size() && (diario[da] & 0xC0) == 0x80) ++da;
    size_t n = diario.copy(out, diario.size() - da, da);
    out[n] = 0;
    return (int) n;
}

extern "C" ni_testo * ni_testo_apri(const char * percorso, int n_ctx, int strati_gpu, int thread, int cache,
                                    int moe_cpu, int da_disco, int mtp, const char * bozza, const char * proiettore, char * err, int err_len) {
    if (!percorso || !*percorso) { err_testo(err, err_len, "Manca il percorso del modello"); return nullptr; }
    static bool avviato = false;
    llama_log_set(ni_log_cattura, nullptr);
    if (!avviato) { llama_backend_init(); avviato = true; }
    try {
        auto t = std::make_unique<ni_testo>();
        common_params & p = t->params;
        p.model.path   = percorso;
        p.n_ctx        = n_ctx > 0 ? n_ctx : 4096;
        p.n_parallel   = 1;
        p.n_gpu_layers = strati_gpu;
        p.fit_params   = false;
        if (strati_gpu == 0) p.devices = { nullptr }; // scheda grafica spenta davvero, come --device none
        p.warmup       = false;
        p.cpuparams.n_threads = p.cpuparams_batch.n_threads = thread > 0 ? thread : std::max(1, (int) std::thread::hardware_concurrency() / 2); // «common» non lo risolve da solo
        p.speculative.draft.cpuparams.n_threads = p.speculative.draft.cpuparams_batch.n_threads = p.cpuparams.n_threads;
        if (cache == 1) {
            p.cache_type_k = GGML_TYPE_Q8_0; p.cache_type_v = GGML_TYPE_Q8_0;
            p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (moe_cpu > 0) {
            llm_add_n_cpu_ffn_overrides(moe_cpu, LLM_FFN_EXPS_REGEX, p.tensor_buft_overrides);
            p.tensor_buft_overrides.push_back({nullptr, nullptr});
        }
        if (da_disco) { p.load_mode = LLAMA_LOAD_MODE_MMAP; p.lazy_mode = LLAMA_LAZY_MODE_ON; }
        if (mtp) {
            p.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
            p.speculative.draft.n_max = 4;
            if (bozza && *bozza) p.speculative.draft.mparams.path = bozza;
            const auto lim = common_speculative_get_output_limits(p.n_batch, 1, common_speculative_n_max(&p.speculative));
            p.n_outputs_max = lim.total;
            p.n_outputs_max_per_seq = lim.per_seq;
        }
        annota("neuron: apro il modello | contesto " + std::to_string(p.n_ctx) + " | scheda grafica " + (strati_gpu == 0 ? "spenta" : "accesa") +
               " | thread " + std::to_string(p.cpuparams.n_threads) + " | cache " + (cache == 1 ? "q8_0" : "f16") + " | esperti sulla CPU " + std::to_string(moe_cpu) +
               " | Engram su disco " + (da_disco ? "si" : "no") + " | MTP " + (mtp ? "si" : "no"));
        t->init = common_init_from_params(p);
        llama_log_set(ni_log_cattura, nullptr); // «common» mette il suo
        t->modello = t->init ? t->init->model() : nullptr;
        t->ctx     = t->init ? t->init->context() : nullptr;
        if (!t->modello || !t->ctx) {
            annota("neuron: il modello non si è aperto");
            err_testo(err, err_len, "Il modello non si apre: file di un tipo sconosciuto, o manca la memoria");
            return nullptr;
        }
        // Il GGUF di Neuron impara una sola chiamata. llama.cpp non considera
        // il suo delimitatore un fine-turno e il modello continuerebbe a scrivere.
        char nome[128] = {};
        if (llama_model_meta_val_str(t->modello, "general.name", nome, sizeof(nome)) > 0 &&
            std::string(nome) == "FunctionGemma Neuron") {
            const auto fine = common_tokenize(t->ctx, "<end_function_call>", false, true);
            if (fine.size() == 1 && common_token_to_piece(t->ctx, fine.front()) == "<end_function_call>") {
                t->fine_chiamata = fine.front();
            }
        }
        if (mtp) {
            common_params pd = common_base_params_to_speculative(p);
            t->spec_init = common_speculative_init_from_params(pd, t->modello, t->ctx);
            if (!t->spec_init || !t->spec_init->context()) {
                err_testo(err, err_len, "La decodifica veloce (MTP) non parte con questo modello: spegnila nelle Avanzate");
                return nullptr;
            }
            p.speculative.draft.ctx_tgt = t->ctx;
            p.speculative.draft.ctx_dft = t->spec_init->context();
            // la prova «si può accorciare la memoria?» la svuota: si fa qui una volta, mai dopo aver letto il testo
            t->ckpt_tgt = common_context_can_seq_rm(t->ctx) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
            t->ckpt_dft = common_context_can_seq_rm(t->spec_init->context()) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        }
        if (proiettore && *proiettore) {
            mtmd_helper_log_set(ni_log_cattura, nullptr);
            mtmd_context_params mp = mtmd_context_params_default();
            mp.use_gpu = strati_gpu != 0;
            mp.print_timings = false;
            mp.n_threads = p.cpuparams.n_threads;
            mp.warmup = false;
            t->occhi = mtmd_init_from_file(proiettore, t->modello, mp);
            if (!t->occhi) {
                annota("neuron: Vision non parte");
                err_testo(err, err_len, "Vision non parte con questo modello: spegnila, o guarda il log");
                return nullptr;
            }
            annota("neuron: Vision pronta");
        }
        llama_log_set(ni_log_cattura, nullptr);
        return t.release();
    } catch (const std::exception & e) {
        err_testo(err, err_len, e.what());
        return nullptr;
    }
}

extern "C" void ni_testo_chiudi(ni_testo * t) {
    if (!t) return;
    if (t->occhi) { mtmd_free(t->occhi); t->occhi = nullptr; }
    t->spec_init.reset();
    t->init.reset();
    delete t;
}

static bool decodifica(llama_context * ctx, common_batch & b) {
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0;
}

extern "C" int ni_testo_vincoli(ni_testo * t, const char * grammatica, int limite) {
    if (!t || !grammatica || limite < 0) return 1;
    try { t->grammatica = grammatica; t->limite_prompt = limite; return 0; }
    catch (...) { return 1; }
}

extern "C" int ni_testo_genera(ni_testo * t, const char * prompt, const unsigned char * immagine, int immagine_len, int ragionamento, int max_token, float temp, float top_p, int top_k,
                               float min_p, char * out, int out_len, int * proposti, int * accettati, char * err, int err_len) {
    if (!t || !prompt || !out || out_len < 1) { err_testo(err, err_len, "Chiamata non valida"); return 1; }
    out[0] = 0;
    try {
        llama_context * ctx = t->ctx;
        llama_context * dft = t->spec_init ? t->spec_init->context() : nullptr;
        const llama_vocab * vocab = llama_model_get_vocab(t->modello);
        llama_memory_clear(llama_get_memory(ctx), true);
        if (dft) llama_memory_clear(llama_get_memory(dft), true);

        const bool vede = immagine && immagine_len > 0;
        if (vede && !t->occhi) { err_testo(err, err_len, "Questo modello è montato senza Vision: accendila e premi Rimonta"); return 10; }
        std::string messaggio = prompt;
        if (vede) {
            messaggio = std::string(mtmd_default_marker()) + "\n" + messaggio;
            if (ragionamento <= -2) ragionamento = -1;
        }
        std::string letto = prompt;
        bool speciali = true;
        if (ragionamento > -2) { // conversazione: il testo è il messaggio dell'utente, lo veste il modello di chat del GGUF
            auto modelli = common_chat_templates_init(t->modello, "");
            common_chat_templates_inputs in;
            common_chat_msg m;
            m.role = "user";
            m.content = messaggio;
            in.messages = { m };
            in.add_generation_prompt = true;
            in.use_jinja = true;
            if (ragionamento >= 0) in.enable_thinking = ragionamento == 1;
            letto = common_chat_templates_apply(modelli.get(), in).prompt.str();
            // il modello di chat scrive spesso lui l'inizio del testo: non va messo due volte
            const llama_token bos = llama_vocab_bos(vocab);
            if (bos != LLAMA_TOKEN_NULL) {
                const std::string b = common_token_to_piece(ctx, bos, true);
                if (!b.empty() && letto.compare(0, b.size(), b) == 0) speciali = false;
            }
        }
        llama_tokens inp = common_tokenize(ctx, letto, speciali, true);
        annota(std::string("neuron: genero | ") + (ragionamento <= -2 ? "testo nudo" : ragionamento < 0 ? "ragionamento auto" : ragionamento ? "ragionamento acceso" : "ragionamento spento") +
               " | letti " + std::to_string(inp.size()) + " token | temperatura " + std::to_string(temp) + " | top p " + std::to_string(top_p) +
               " | top k " + std::to_string(top_k) + " | min p " + std::to_string(min_p));
        if (inp.empty()) { err_testo(err, err_len, "Il testo è vuoto"); return 2; }
        if (t->limite_prompt && (int) inp.size() > t->limite_prompt) {
            err_testo(err, err_len, "Scrivi una richiesta più corta"); return 3;
        }
        const int n_ctx = (int) llama_n_ctx(ctx);
        if ((int) inp.size() > n_ctx - 8) { err_testo(err, err_len, "Il testo è più lungo del contesto del modello"); return 3; }
        if (max_token <= 0) max_token = 512;
        max_token = std::min(max_token, n_ctx - (int) inp.size() - 4);
        const llama_seq_id seq = 0;
        const int blocco = (int) llama_n_batch(ctx);

        common_params_sampling sp;
        sp.temp = temp; sp.top_p = top_p; sp.top_k = top_k; sp.min_p = min_p;
        if (temp <= 0) { sp.top_k = 1; }
        if (!t->grammatica.empty()) {
            if (dft) { err_testo(err, err_len, "La grammatica non è disponibile con MTP"); return 4; }
            sp.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, t->grammatica);
        }
        common_sampler_ptr smpl(common_sampler_init(t->modello, sp));
        if (!smpl) { err_testo(err, err_len, "Non riesco a preparare la risposta"); return 4; }

        common_speculative_ptr spec;
        if (dft && vede) annota("neuron: con un'immagine la decodifica veloce si salta");
        if (dft && !vede) {
            spec.reset(common_speculative_init(t->params.speculative, 1));
            if (!spec) { err_testo(err, err_len, "La decodifica veloce (MTP) non parte con questo modello"); return 5; }
        }
        llama_pos dopo_immagine = 0;
        if (vede) {
            mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_buf(t->occhi, immagine, (size_t) immagine_len, false, mtmd_helper_init_opt_default());
            if (!bw.bitmap) { err_testo(err, err_len, "Non riesco a leggere questa immagine"); return 11; }
            std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bmp(bw.bitmap, mtmd_bitmap_free);
            std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> pezzi(mtmd_input_chunks_init(), mtmd_input_chunks_free);
            mtmd_input_text it { letto.c_str(), letto.size(), speciali, true };
            const mtmd_bitmap * bb[] = { bmp.get() };
            if (mtmd_tokenize(t->occhi, pezzi.get(), &it, bb, 1) != 0) { err_testo(err, err_len, "Il modello non riesce a preparare l'immagine"); return 12; }
            const int quanti = (int) mtmd_helper_get_n_tokens(pezzi.get());
            annota("neuron: immagine letta | " + std::to_string(quanti) + " token in tutto");
            if (quanti > n_ctx - 8) { err_testo(err, err_len, "Immagine e testo sono più lunghi del contesto: alza il Contesto e premi Rimonta"); return 3; }
            max_token = std::min(max_token, n_ctx - quanti - 4);
            if (mtmd_helper_eval_chunks(t->occhi, ctx, pezzi.get(), 0, seq, blocco, true, &dopo_immagine) != 0) {
                err_testo(err, err_len, "Il modello non è riuscito a guardare l'immagine"); return 13;
            }
        }
        // tutto il testo tranne l'ultimo token, a pezzi
        for (int i = 0; !vede && i < (int) inp.size() - 1; i += blocco) {
            common_batch b(ctx);
            const int fine = std::min(i + blocco, (int) inp.size() - 1);
            for (int j = i; j < fine; ++j) b.add(inp[j], j, seq, false);
            if (!decodifica(ctx, b) || (spec && !common_speculative_process(spec.get(), b))) {
                err_testo(err, err_len, "Il modello non è riuscito a leggere il testo"); return 6;
            }
        }
        llama_token id_last = inp.back();
        llama_tokens visti(inp.begin(), inp.end() - 1);
        int n_past = (int) inp.size() - 1;
        if (spec) common_speculative_begin(spec.get(), seq, visti);

        const bool ckpt_tgt = spec && t->ckpt_tgt;
        const bool ckpt_dft = spec && t->ckpt_dft;
        common_prompt_checkpoint ckpt;
        llama_tokens bozza;
        std::string testo;
        int n = 0, prop = 0, acc = 0;
        bool fine = false;
        if (vede) { // il primo token esce dalla lettura dell'immagine; le posizioni le dice mtmd, non si contano
            id_last = common_sampler_sample(smpl.get(), ctx, -1);
            common_sampler_accept(smpl.get(), id_last, true);
            n_past = (int) dopo_immagine;
            if (llama_vocab_is_eog(vocab, id_last)) fine = true;
            else { testo += common_token_to_piece(ctx, id_last); ++n; }
        }
        common_batch b(ctx);
        while (!fine && n < max_token) {
            if (spec && bozza.empty()) {
                ckpt.update_pos(visti.size(), llama_memory_seq_pos_min(llama_get_memory(ctx), seq), llama_memory_seq_pos_max(llama_get_memory(ctx), seq));
                if (ckpt_dft) ckpt.update_dft(dft, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                auto & dp = common_speculative_get_draft_params(spec.get(), seq);
                dp = {};
                dp.drafting = true;
                dp.n_max   = std::max(0, std::min(n_ctx - n_past - 2, max_token - n - 1));
                dp.pos0    = n_past;
                dp.id_last = id_last;
                dp.prompt  = &visti;
                dp.result  = &bozza;
                common_speculative_draft(spec.get());
                if (!bozza.empty() && ckpt_tgt) ckpt.update_tgt(ctx, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                if (ckpt_dft) ckpt.load_dft(dft, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                llama_memory_seq_rm(llama_get_memory(dft), seq, ckpt.pos_max + 1, -1);
            }
            b.clear();
            b.add(id_last, n_past++, seq, true);
            for (size_t i = 0; i < bozza.size(); ++i) b.add(bozza[i], n_past + i, seq, true);
            if (!decodifica(ctx, b) || (spec && !common_speculative_process(spec.get(), b))) {
                err_testo(err, err_len, "Il modello si è fermato mentre rispondeva"); return 7;
            }
            common_sampler_ptr salvato;
            if (ckpt_tgt) salvato.reset(common_sampler_clone(smpl.get()));
            const size_t n_bozza = bozza.size();
            auto ids = common_sampler_sample_and_accept_n(smpl.get(), ctx, bozza);
            if (ids.empty()) { err_testo(err, err_len, "Il modello non ha dato nessuna risposta"); return 8; }
            if (ckpt_tgt && ids.size() - 1 < n_bozza) {
                // memoria che non si accorcia: si torna al punto salvato e si rifanno solo i token accettati
                bozza = std::move(ids);
                ckpt.load_tgt(ctx, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                llama_memory_seq_rm(llama_get_memory(ctx), seq, ckpt.pos_max + 1, -1);
                if (ckpt_dft) ckpt.load_dft(dft, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                llama_memory_seq_rm(llama_get_memory(dft), seq, ckpt.pos_max + 1, -1);
                visti.resize(ckpt.n_tokens);
                smpl = std::move(salvato);
                n_past = (int) visti.size();
                continue;
            }
            if (spec) common_speculative_accept(spec.get(), seq, ids.size() - 1);
            n_past += (int) ids.size() - 1;
            prop += (int) n_bozza;
            acc  += (int) ids.size() - 1;
            for (llama_token id : ids) {
                visti.push_back(id_last);
                id_last = id;
                if (llama_vocab_is_eog(vocab, id) || n >= max_token) { fine = true; break; }
                testo += common_token_to_piece(ctx, id);
                ++n;
                if (ragionamento == -2 && id == t->fine_chiamata) { fine = true; break; }
            }
            bozza.clear();
            if (spec) {
                llama_memory_seq_rm(llama_get_memory(ctx), seq, n_past, -1);
                llama_memory_seq_rm(llama_get_memory(dft), seq, n_past, -1);
            }
        }
        size_t lung = std::min(testo.size(), (size_t) out_len - 1);
        while (lung > 0 && lung < testo.size() && (testo[lung] & 0xC0) == 0x80) --lung;
        testo.copy(out, lung);
        out[lung] = 0;
        if (proposti) *proposti = prop;
        if (accettati) *accettati = acc;
        return 0;
    } catch (const std::exception & e) {
        err_testo(err, err_len, e.what());
        return 9;
    }
}
