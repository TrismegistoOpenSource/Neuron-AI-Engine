<h1 align="center">Neuron AI Engine</h1>

<p align="center"><b>The local model runtime that Neuron downloads on demand.</b><br>
llama.cpp and a small C interface, built as one self-contained library.</p>

<p align="center">
<img alt="C / C++" src="https://img.shields.io/badge/C%2FC%2B%2B-llama.cpp-555?style=flat-square">
<img alt="macOS" src="https://img.shields.io/badge/macOS-13.3%2B-555?style=flat-square">
<img alt="MIT" src="https://img.shields.io/badge/license-MIT-555?style=flat-square">
</p>

## Features

- **Text generation** with GGUF models.
- **Constrained output**: an optional GBNF grammar limits what the model can write.
- **Embeddings** for semantic search.
- **Vision**: PNG and JPEG input with models that ship an `mmproj` file.
- **One file**: no other libraries to install next to it.
- **Fully local**: the library is built without curl and without OpenSSL.

## Under the hood

- **llama.cpp at commit `62e9a6c`**, linked statically.
- **Stable C ABI, version 6** (`native/neuron-ia/neuron_ia.h`). The ABI number is part of the release tag.
- **Metal** on Apple Silicon, CPU with Accelerate on Intel Macs.
- **Signed checksums**: Neuron installs the engine only if `SHA256SUMS.txt` carries a valid Ed25519 signature and the file matches it.

## Quick start

You need CMake and the Xcode command line tools.

```bash
git clone https://github.com/ggml-org/llama.cpp llama.cpp
```

```bash
git -C llama.cpp checkout 62e9a6c
```

```bash
bash scripts/ia/costruisci-libreria.sh llama.cpp "$PWD/build/arm64" arm64
```

Use `x86_64` instead of `arm64` for Intel Macs.

## Download

You normally do not download anything by hand: press **Download** in Neuron, under Settings. Files are on the [releases page](https://github.com/TrismegistoOpenSource/Neuron-AI-Engine/releases).

| Build | File |
|---|---|
| macOS, Apple Silicon | `libneuron-ia-macos-arm64.dylib` |
| macOS, Intel | `libneuron-ia-macos-x86_64.dylib` |

Check a file against `SHA256SUMS.txt` with `shasum -a 256 <file>`. The signature is `SHA256SUMS.txt.sig`.

## License

MIT. Bundled components are listed in [THIRD-PARTY.md](THIRD-PARTY.md).
