# Third-party components

The engine binaries statically include the components below. Full license texts are in `licenses/`, and in `THIRD-PARTY-LICENSES.txt` next to each release. Models are not included and carry their own licenses.

| Component | Used for | License |
|---|---|---|
| llama.cpp and ggml (with `common` and `mtmd`), commit `62e9a6c` | running models, text and images | MIT |
| nlohmann/json | chat templates, inside `common` | MIT |
| stb_image | reading PNG and JPEG | MIT or public domain |
| miniaudio | inside `mtmd` | MIT-0 or public domain |
| subprocess.h | inside `mtmd` (disabled: the engine starts no processes) | Unlicense |
| xxHash | hashing, inside `mtmd` | BSD-2-Clause |
| sha256 | hashing | public domain |
| sha1 | hashing | public domain |
| rotate-bits | hashing | MIT |
