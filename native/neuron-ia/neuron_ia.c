/* SPDX-License-Identifier: MIT */
#include "neuron_ia.h"
#include "llama.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef NI_LLAMA_VERSIONE
#define NI_LLAMA_VERSIONE "sconosciuta"
#endif

/* shortcut: llama_batch/llama_decode sono segnate «deprecate» in llama.cpp 1.1.1-dev (62e9a6c) ma funzionano; la versione
 * di llama.cpp è fissata (D-218), quindi si usano le più semplici. Si cambia quando si cambia versione. */
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

struct ni_modello {
    struct llama_model * modello;
    struct llama_context * ctx;
    int dim;
    int n_ctx;
};

static void errore(char * err, int err_len, const char * msg) {
    if (err && err_len > 0) snprintf(err, (size_t)err_len, "%s", msg);
}

extern void ni_log_cattura(enum ggml_log_level livello, const char * testo, void * dati); /* neuron_testo.cpp */

NI_API int ni_abi(void) { return NI_ABI; }

NI_API const char * ni_versione(void) { return "neuron-ia " "6" " / llama.cpp " NI_LLAMA_VERSIONE; }

NI_API ni_modello * ni_apri(const char * percorso, int ruolo, int n_ctx, char * err, int err_len) {
    if (!percorso || !*percorso) { errore(err, err_len, "Manca il percorso del modello"); return NULL; }
    if (ruolo != NI_RUOLO_EMBEDDING) { errore(err, err_len, "Questo ruolo non è ancora disponibile"); return NULL; }
    if (n_ctx <= 0) n_ctx = 2048;

    static int avviato = 0;
    if (!avviato) { llama_log_set(ni_log_cattura, NULL); llama_backend_init(); avviato = 1; }

    struct llama_model_params mp = llama_model_default_params();
    struct llama_model * modello = llama_model_load_from_file(percorso, mp);
    if (!modello) { errore(err, err_len, "Il file non è un modello leggibile (o è di un tipo che questa versione non conosce)"); return NULL; }

    int train = llama_model_n_ctx_train(modello);
    if (train > 0 && n_ctx > train) n_ctx = train;

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)n_ctx;
    cp.n_batch = (uint32_t)n_ctx;  /* un testo intero in un solo passo: i modelli di embedding lo vogliono */
    cp.n_ubatch = (uint32_t)n_ctx;
    cp.embeddings = true;
    struct llama_context * ctx = llama_init_from_model(modello, cp);
    if (!ctx) { llama_model_free(modello); errore(err, err_len, "Non riesco a preparare il modello: forse manca la memoria"); return NULL; }
    if (llama_pooling_type(ctx) == LLAMA_POOLING_TYPE_NONE) {
        llama_free(ctx); llama_model_free(modello);
        errore(err, err_len, "Questo modello non produce vettori per testo: non è un modello di embedding");
        return NULL;
    }

    ni_modello * m = (ni_modello *)calloc(1, sizeof *m);
    if (!m) { llama_free(ctx); llama_model_free(modello); errore(err, err_len, "Memoria esaurita"); return NULL; }
    m->modello = modello; m->ctx = ctx; m->n_ctx = n_ctx;
    m->dim = llama_model_n_embd_out(modello);
    if (m->dim <= 0) m->dim = llama_model_n_embd(modello);
    return m;
}

NI_API void ni_chiudi(ni_modello * m) {
    if (!m) return;
    llama_free(m->ctx);
    llama_model_free(m->modello);
    free(m);
}

NI_API int ni_dimensione(const ni_modello * m) { return m ? m->dim : 0; }

NI_API int ni_incorpora(ni_modello * m, const char * testo, float * out, int dim, char * err, int err_len) {
    if (!m || !testo || !out) { errore(err, err_len, "Chiamata non valida"); return 1; }
    if (dim != m->dim) { errore(err, err_len, "La dimensione dei vettori non corrisponde"); return 2; }

    const struct llama_vocab * vocab = llama_model_get_vocab(m->modello);
    size_t len = strlen(testo);
    if (len == 0) { errore(err, err_len, "Il testo è vuoto"); return 3; }
    /* al massimo un token per byte, più i token speciali */
    int cap = (int)(len < 2000000000u ? len : 2000000000u) + 8;
    llama_token * tok = (llama_token *)malloc(sizeof(llama_token) * (size_t)cap);
    if (!tok) { errore(err, err_len, "Memoria esaurita"); return 4; }
    int n = llama_tokenize(vocab, testo, (int32_t)len, tok, cap, true, false);
    if (n <= 0) { free(tok); errore(err, err_len, "Non riesco a leggere il testo"); return 5; }
    if (n > m->n_ctx) { /* troppo lungo: si tiene l'inizio e si rimette in fondo l'ultimo token (di solito la fine del testo) */
        tok[m->n_ctx - 1] = tok[n - 1];
        n = m->n_ctx;
    }

    llama_memory_clear(llama_get_memory(m->ctx), true);
    struct llama_batch b = llama_batch_get_one(tok, n);
    int r = llama_decode(m->ctx, b);
    free(tok);
    if (r != 0) { errore(err, err_len, "Il modello non è riuscito a leggere il testo"); return 6; }

    const float * e = llama_get_embeddings_seq(m->ctx, 0);
    if (!e) { errore(err, err_len, "Il modello non ha dato nessun vettore"); return 7; }
    double s = 0;
    for (int i = 0; i < dim; i++) s += (double)e[i] * (double)e[i];
    s = sqrt(s);
    if (!(s > 0) || !isfinite(s)) { errore(err, err_len, "Il vettore calcolato non è valido"); return 8; }
    for (int i = 0; i < dim; i++) out[i] = (float)((double)e[i] / s);
    return 0;
}
