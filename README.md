# Local LLM Bench: speed of local LLMs on any PC

**English** | [Español](README.es.md)

A kit to measure the real speed of language models running on your own PC with **llama.cpp**.
It saves the results in an open format, one file per machine, and generates **analytical and comparison charts**.
It started with one or two **NVIDIA RTX 3090 (24 GB)**, with or without **NVLink**, **AMD Ryzen X3D** processors
and an HP mini PC with a **Radeon 780M** iGPU; the goal is to compare many hardware configurations and operating systems.

> **Authors:** project by **Alcides A. Benitez** together with **Claude Pro (Opus 5.5, medium effort)** by Anthropic.
> **Date:** October 23, 2026.
>
> The scripts, the model list and the detailed guide ([LEEME.md](LEEME.md)) are in Spanish.
> The results page has a language selector (English, Spanish, Portuguese, German, French, Hindi and Chinese).

---

## Goal

Answer questions like these with measured data, not estimates:

- Which models fit in 24 GB (or 48 GB) of VRAM, and how fast do they respond?
- How much does each model slow down as the conversation builds up context (4K, 16K tokens)?
- Is a large quantized model better than a small one with more precision?
- How much do the CPU (7800X3D vs. 9950X3D) and DDR5 RAM matter for models that don't fully fit on the GPU?
- How much does a second RTX 3090 add? And how much does an **NVLink** bridge contribute?

## Project basis

- The starting point is the r/LocalLLaMA post
  [*How to easily benchmark your models with…*](https://www.reddit.com/r/LocalLLaMA/comments/1qp8sov/how_to_easily_benchmark_your_models_with/).
  That post introduces [**llama-benchy**](https://github.com/eugr/llama-benchy), which measures any OpenAI-compatible server in the style of `llama-bench`.
- The inference server is [**llama.cpp**](https://github.com/ggml-org/llama.cpp) (`llama-server`). It downloads GGUF models directly from Hugging Face.
- The multi-GPU setup (`-sm layer`, `-sm tensor`, `GGML_CUDA_P2P`) follows the
  [official llama.cpp multi-GPU guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md).

## Continuation of the HP 805 G9 project

This repo also continues the tests from
[llm-local-hp-805-g9](https://github.com/aabenitez/llm-local-hp-805-g9), which were run on an HP Elite SFF 805 G9
with the Radeon 780M iGPU. The following was brought over:

- **The same models**, with the same repos and quantizations: they are at the end of `modelos.txt`.
- **The HP measurements**, now in `datos/equipos/HP-805G9-780M.json`.
- **`bench_rapido.ps1`**, which repeats on the 3090 the exact command used on the HP
  (`llama-bench -fa on -p 512 -n 128 -d 0,4096,16384`) and saves the results in the same format.
  That way the numbers from both machines can be compared.
- **`index.html`**, the HP chart page, now with a machine selector, a comparison table and a language selector.
  It works with GitHub Pages.
- **`servidor/`**, the everyday server in router mode (`modelos.ini` + `modelos.bat`), adapted to CUDA and 24 GB of VRAM.

The numbers from `bench_rapido` and from `bench_windows`/`bench_linux` **are not mixed**:
the first measures the engine directly with `llama-bench`, while the others measure through the server with llama-benchy.

## Compatibility

| Component | Supported |
|---|---|
| **Operating system** | Linux (bash) and Windows 10/11 (PowerShell 5.1 or 7) |
| **GPU** | 1 or 2x NVIDIA RTX 3090 24 GB, with or without NVLink. Other NVIDIA GPUs work by adjusting the model list. |
| **CPU** | Designed for AMD Ryzen 7 7800X3D (8 cores) and Ryzen 9 9950X3D (16 cores); any x86-64 CPU works |
| **RAM** | 32 or 64 GB DDR5. Models that need more RAM are skipped automatically. |
| **Software requirements** | NVIDIA driver (`nvidia-smi`), llama.cpp built with CUDA, [uv](https://docs.astral.sh/uv/) (`uvx`) and `curl` (on Linux) |
| **Charts** | Python 3 with matplotlib (`uv run --with matplotlib ...`) |

## Contents

| File | Description |
|---|---|
| `bench_linux.sh` | Benchmark script for Linux |
| `bench_windows.ps1` / `bench_windows.bat` | Benchmark script for Windows. The `.bat` avoids having to change the ExecutionPolicy. |
| `modelos.txt` | Editable list of models, context, minimum RAM and per-model flags |
| `generar_graficos.py` | Generates the charts, the CSV files and the HTML report |
| `herramientas/medir.py` | **Cross-platform quick measurement** (Windows, Linux, macOS; CUDA, ROCm, Vulkan, Metal, SYCL or CPU only) with `llama-bench`, comparable across all machines |
| `bench_rapido.ps1` / `bench_rapido.bat` | The original Windows + NVIDIA version of the quick measurement; same results and format as `medir.py`. With 2 GPUs it measures the `1gpu`, `2gpu-layer` and `2gpu-tensor` modes |
| `datos/equipos/<machine>.json` | One file per machine: its card (hardware, command used, notes) and all its `bench_rapido` measurements |
| `datos/esquema.json` | Data format (JSON Schema), versioned |
| `datos/indice.json` | All machines in a single file, read by the page. Generated, do not edit by hand |
| `datos/traducciones.json` | Translations of the machine-card notes and chips into English, Portuguese, German, French, Hindi and Chinese |
| `herramientas/generar_indice.py` | Validates `datos/equipos/` and builds `datos/indice.json` (also runs on GitHub on every push and pull request) |
| `herramientas/equipo_desde_issue.py` | Turns an "Add my machine" issue into a machine file and a pull request (used by a GitHub Action) |
| `CONTRIBUTING.md` | How to share results and contribute |
| `LICENSE` / `LICENSE-DATA` | Licenses: MIT for the code, CC BY 4.0 for the data |
| `herramientas/test_medir.py` | Tests for `medir.py` with sample outputs from every backend (run on GitHub on Linux, macOS and Windows) |
| `index.html` | Page with tables and charts from `datos/` (GitHub Pages) |
| `servidor/` | Everyday server with every model and a model picker in the chat (`modelos.ini`, `modelos.bat`, `descargar-modelos.bat` and their `.sh` versions) |
| `LEEME.md` | Detailed guide (in Spanish): installation, usage, options and NVLink |

## Quick start

Linux:
```bash
./bench_linux.sh --etiqueta 7800X3D-64GB
```

Windows:
```bat
bench_windows.bat -Etiqueta 9950X3D-64GB
```

Charts:
```bash
uv run --with matplotlib generar_graficos.py
```

Quick measurement, comparable across all machines (any OS; needs Python 3.8+ and llama.cpp's `llama-bench`):
```bash
python herramientas/medir.py --listar     # shows the detected GPUs, the machine id and the models, without measuring
python herramientas/medir.py              # measures the HP models on the first GPU
python herramientas/medir.py --solo gpt-oss-20b,lfm2.5-8b-q4 --dispositivo Vulkan0
```

On Windows with NVIDIA, `bench_rapido.bat` does the same.

The same HP models with the full benchmark (llama-benchy):
```bat
bench_windows.bat -Solo "gpt-oss-20b,qwen3-coder-30b-q4,qwen3.6-35b-iq4,gemma4-26b-q4,glm-4.7-flash-q4,lfm2.5-8b-q4,nemotron-nano-9b-q4,qwen2.5-coder-7b-q4,nemotron-9b-opencode-q4,gemma4-e4b-q4,nemotron3.5-lightning-q4"
```

Everyday server, with the chat at `http://127.0.0.1:8080`:
```bat
servidor\modelos.bat
```

With two GPUs, the script tests the `1gpu`, `2gpu-layer` and `2gpu-tensor` modes and detects NVLink automatically.
To compare with and without NVLink you need two runs; the step-by-step is in section 5 of [LEEME.md](LEEME.md) (in Spanish).

## Adding a machine

1. Run `python herramientas/medir.py` on your PC (or `bench_rapido.bat` on Windows + NVIDIA). It creates or updates `datos/equipos/<machine>.json` and regenerates `datos/indice.json`.
2. Check the page locally (see section 6 of [LEEME.md](LEEME.md)).
3. Share it:
   - **Without git:** paste the machine file in the [Add my machine](https://github.com/aabenitez/local-llm-bench/issues/new?template=nuevo-equipo.yml) form.
     A bot validates it and opens the pull request.
   - **With git:** open a pull request with those two files. GitHub validates the data against `datos/esquema.json`.

Details in [CONTRIBUTING.md](CONTRIBUTING.md).

If you edit a machine file by hand, run `python herramientas/generar_indice.py` before committing.
`medir.py` works with any llama.cpp backend: CUDA (NVIDIA), ROCm or Vulkan (AMD, Intel, NVIDIA), Metal (Apple) or CPU only.
It detects the GPUs with `llama-bench --list-devices`, so it doesn't depend on vendor tools.
On Linux, RAM speed needs `dmidecode` with root permissions; without it, the speed is left blank.

## What it measures and generates

Each model runs with llama-server and is measured with llama-benchy, with 3 repetitions by default (mean ± standard deviation):

- **Generation (tg, tokens/s):** how fast the model writes.
- **Prompt reading (pp, tokens/s):** how fast it processes the input.
- **Time to first token (TTFT).**
- Each measurement is repeated with **0, 4K and 16K tokens of prior context**, and optionally with several concurrent users.
- During the test, `nvidia-smi` records the **VRAM, utilization, power draw and temperature** of each GPU, along with the model **load time**.
- The machine details are also recorded: CPU, cores, RAM, GPUs, driver, NVLink/PCIe topology and llama.cpp version.

Results go to `resultados/<date>_<label>/` and, when the charts are generated, to `resultados/informe/`:

| Output | Contents |
|---|---|
| `informe.html` | Report (in Spanish) with a machine table, a per-model summary and all the charts |
| `resumen.csv` / `resumen_excel.csv` | Consolidated data; the second version uses `;` and decimal commas for Spanish-locale Excel |
| 01–03 | Generation and prompt speed, with no context and with long context |
| 04–05 | Heat maps of generation and TTFT by context, per configuration |
| 06 | Degradation: what percentage of its speed each model keeps as the context fills up |
| 07 | VRAM used against the 24 GB and 48 GB limits |
| 08 | Energy efficiency (tokens per joule) |
| 09 | Load time |
| 10 | Scatter plot of VRAM vs. speed |
| 11 | Concurrency (if measured with several users) |
| 12–13 | Percentage comparison of each configuration against the baseline |
| 14 | **NVLink effect**, mode by mode (if there are runs with and without NVLink) |

## Supported models (default list)

All of them are GGUF files that llama.cpp downloads from Hugging Face. You can add or remove models, or change the quantization, in `modelos.txt`.

| Model | Quantization | Approx. VRAM | Requirement |
|---|---|---|---|
| Qwen3 8B | Q4_K_M and Q8_0 | 6–10 GB | 1 GPU |
| Llama 3.1 8B Instruct | Q4_K_M | ~6 GB | 1 GPU |
| Qwen3 14B | Q4_K_M | ~10 GB | 1 GPU |
| gpt-oss-20b | MXFP4 (native) | ~13 GB | 1 GPU |
| Mistral Small 3.2 24B Instruct | Q4_K_M | ~16 GB | 1 GPU |
| Gemma 3 27B IT | Q4_K_M | ~20 GB | 1 GPU (q8_0 KV cache) |
| Qwen3 32B | Q4_K_M | ~23 GB | 1 GPU (q8_0 KV cache) |
| Qwen3 30B-A3B Instruct 2507 (MoE) | Q4_K_M | ~20 GB | 1 GPU |
| Qwen3-Coder 30B-A3B Instruct (MoE) | Q4_K_M | ~20 GB | 1 GPU |
| Qwen3 30B-A3B Instruct 2507 (MoE) | Q8_0 | ~33 GB | Hybrid GPU+CPU with 1 GPU; fully on GPU with 2 GPUs |
| gpt-oss-120b (MoE) | MXFP4 (native) | ~65 GB | Hybrid GPU+CPU, 64 GB of RAM |
| Llama 3.3 70B Instruct | IQ4_XS | ~38 GB | 2 GPUs |
| Qwen3 32B | Q8_0 | ~35 GB | 2 GPUs |
| Gemma 3 27B IT | Q8_0 | ~29 GB | 2 GPUs |
| GLM-4.5-Air (MoE) | Q4_K_M | ~73 GB | 2 GPUs + CPU, 64 GB of RAM |

Models carried over from the HP 805 G9 (file size measured on the HP):

| Model | Quantization | File | Requirement |
|---|---|---|---|
| LFM2.5-8B-A1B (MoE) | Q4_K_M | 4.8 GiB | 1 GPU |
| Qwen2.5-Coder 7B Instruct | Q4_K_M | 4.4 GiB | 1 GPU |
| Nemotron Nano 9B v2 | Q4_K_M | 6.1 GiB | 1 GPU |
| Nemotron-9B-OpenCode | Q4_K_M | ~5.7 GB | 1 GPU |
| Gemma 4 E4B IT | Q4_K_M | 4.62 GiB | 1 GPU |
| Gemma 4 26B A4B IT (MoE) | UD-Q4_K_M | 15.8 GiB | 1 GPU |
| GLM-4.7-Flash (MoE) | UD-Q4_K_XL | 16.3 GiB | 1 GPU |
| Qwen3.6-35B-A3B (MoE) | IQ4_XS | 17.6 GiB | 1 GPU |
| Nemotron 3.5 Lightning 30B A3B (MoE) | UD-Q4_K_M | 23.5 GiB | 1 GPU, very tight (peak 24,223 of 24,576 MiB at 32k); use `--n-cpu-moe 2` if memory runs out |

gpt-oss-20b and Qwen3-Coder 30B-A3B were also used on the HP; they are in the table above.

"Hybrid" models (`--n-cpu-moe`) keep part of the MoE experts on the CPU and system RAM.
They are the ones that show differences between processors and memory configurations.

## Notes

- The first run downloads the models: about 250 GB with the full list. The load time of that run includes the download.
- llama.cpp's `2gpu-tensor` mode is experimental: it does not support many MoE models or a quantized KV cache.
- The `--n-cpu-moe` values are estimates and should be tuned for each machine.

## License

- **Code** (scripts, tools, page): [MIT](LICENSE).
- **Data** (`datos/`): [CC BY 4.0](LICENSE-DATA). You can reuse it for any purpose, including commercially,
  as long as you credit *Local LLM Bench (https://github.com/aabenitez/local-llm-bench), by Alcides A. Benitez and contributors*.
- Contributions are accepted under the same terms: code under MIT, measurements under CC BY 4.0.
- llama.cpp, llama-benchy and each model keep their own licenses.
