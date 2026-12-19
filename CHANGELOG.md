# Changelog

## [abi6] - 2026-12-19

### Added
- **Constrained output**: `ni_testo_vincoli` sets an optional GBNF grammar for text generation.
- **Prompt limit**: the same call sets a maximum prompt length in tokens; longer requests are refused.

### Upgrade notes
- The ABI number changes from 5 to 6: a version of Neuron built for ABI 5 does not load this engine.

## [abi5] - 2026-12-19

### Added
- **Text generation** with local GGUF models, based on llama.cpp `62e9a6c`.
- **Embeddings** for semantic search.
- **Vision**: PNG and JPEG input with an `mmproj` file.
- **Function calls**: with FunctionGemma for Neuron, generation stops right after the end of the call.
- **macOS builds** for Apple Silicon (Metal) and Intel (CPU).

[abi6]: https://github.com/TrismegistoOpenSource/Neuron-AI-Engine/compare/motore-ia-abi5...motore-ia-abi6
[abi5]: https://github.com/TrismegistoOpenSource/Neuron-AI-Engine/releases/tag/motore-ia-abi5
