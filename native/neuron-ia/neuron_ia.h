/* SPDX-License-Identifier: MIT */
/* neuron-ia: involucro C di Neuron attorno a llama.cpp (D-218). Solo funzioni con puntatori, interi e float:
 * niente struct passate per valore, così Go le chiama con purego su Mac, Linux e Windows, senza cgo.
 * Se cambia qualcosa qui, si alza NI_ABI e il lato Go (internal/ia/llamacpp) rifiuta le librerie vecchie. */
#ifndef NEURON_IA_H
#define NEURON_IA_H

#ifdef _WIN32
#define NI_API __declspec(dllexport)
#else
#define NI_API __attribute__((visibility("default")))
#endif

#define NI_ABI 6

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ni_modello ni_modello;

enum { NI_RUOLO_EMBEDDING = 0 }; /* il ruolo «testo» arriva con FunctionGemma (fasi 13 e 14) */

/* Numero di compatibilità fra questa libreria e il lato Go. */
NI_API int ni_abi(void);
/* Versione leggibile («neuron-ia 3 / llama.cpp 1.1.1-dev 62e9a6c»): vale finché la libreria è aperta. */
NI_API const char * ni_versione(void);

/* Apre un modello GGUF. n_ctx = testo massimo in token (0 = 2048). Torna NULL e scrive l'errore in err. */
NI_API ni_modello * ni_apri(const char * percorso, int ruolo, int n_ctx, char * err, int err_len);
/* Modelli di testo (neuron_testo.cpp). strati_gpu: -1 = tutti, 0 = solo CPU. thread: 0 = sceglie llama.cpp. cache: 0 = f16, 1 = q8_0.
 * moe_cpu: esperti dei primi N strati sulla CPU. da_disco: tabelle grandi (Engram) lette dal disco quando servono.
 * proiettore: il GGUF mmproj per far leggere le immagini (Vision), "" = senza.
 * mtp: decodifica veloce; bozza = GGUF del modello MTP se è un file a parte, "" se è dentro il modello. */
typedef struct ni_testo ni_testo;
NI_API ni_testo * ni_testo_apri(const char * percorso, int n_ctx, int strati_gpu, int thread, int cache,
                                int moe_cpu, int da_disco, int mtp, const char * bozza, const char * proiettore, char * err, int err_len);
NI_API void ni_testo_chiudi(ni_testo * t);
/* Le ultime righe del diario di llama.cpp (UTF-8, terminate da 0). Torna quanti byte ha scritto. */
NI_API int ni_log_leggi(char * out, int out_len);
/* ragionamento: -2 = `prompt` si continua com'è; altrimenti è un messaggio dell'utente e passa dal modello di chat: -1 auto, 0 spento, 1 acceso. */
/* Continua il testo `prompt`. temp <= 0 = sempre il token più probabile. Scrive la risposta UTF-8 in out. Torna 0 se va bene. */
/* Vincoli per la prossima generazione: grammatica GBNF e limite del prompt in token. */
NI_API int ni_testo_vincoli(ni_testo * t, const char * grammatica, int limite);
NI_API int ni_testo_genera(ni_testo * t, const char * prompt, const unsigned char * immagine, int immagine_len, int ragionamento, int max_token, float temp, float top_p, int top_k, float min_p,
                           char * out, int out_len, int * proposti, int * accettati, char * err, int err_len);
NI_API void ni_chiudi(ni_modello * m);
/* Dimensione dei vettori (0 se m è NULL). */
NI_API int ni_dimensione(const ni_modello * m);
/* Calcola il vettore di un testo UTF-8: scrive dim float in out, di norma 1. Un testo più lungo del contesto
 * si taglia. Torna 0 se va bene, altrimenti un codice diverso da 0 e l'errore in err. Una chiamata alla volta
 * per modello: il lato Go le mette in fila. */
NI_API int ni_incorpora(ni_modello * m, const char * testo, float * out, int dim, char * err, int err_len);

#ifdef __cplusplus
}
#endif
#endif
