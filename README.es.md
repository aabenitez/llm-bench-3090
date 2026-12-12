# Local LLM Bench: velocidad de LLMs locales en cualquier PC

[English](README.md) | **Español**

Kit para medir la velocidad real de modelos de lenguaje que corren en tu propia PC con **llama.cpp**.
Guarda los resultados en un formato abierto, un archivo por equipo, y genera **gráficos analíticos y comparativos**.
Empezó con una o dos **NVIDIA RTX 3090 (24 GB)**, con o sin **NVLink**, procesadores **AMD Ryzen X3D**
y una mini PC HP con la iGPU **Radeon 780M**; el objetivo es comparar muchas configuraciones de hardware y sistemas operativos.

> **Autoría:** proyecto realizado por **Alcides A. Benitez** junto con **Claude Pro (Opus 5.5, esfuerzo medio)** de Anthropic.
> **Fecha:** 23 de octubre de 2026.

---

## Objetivo

Responder con datos medidos, no con estimaciones, preguntas como:

- ¿Qué modelos entran en 24 GB (o 48 GB) de VRAM y a qué velocidad responden?
- ¿Cuánto se frena cada modelo cuando la conversación acumula contexto (4K, 16K tokens)?
- ¿Conviene más un modelo grande cuantizado o uno chico con más precisión?
- ¿Cuánto influye la CPU (7800X3D frente a 9950X3D) y la RAM DDR5 en los modelos que no entran del todo en la GPU?
- ¿Cuánto se gana con una segunda RTX 3090? ¿Y cuánto aporta el puente **NVLink**?

## Base del proyecto

- Toma como punto de partida el post de r/LocalLLaMA
  [*How to easily benchmark your models with…*](https://www.reddit.com/r/LocalLLaMA/comments/1qp8sov/how_to_easily_benchmark_your_models_with/).
  Ese post presenta la herramienta [**llama-benchy**](https://github.com/eugr/llama-benchy), que mide al estilo `llama-bench` cualquier servidor compatible con OpenAI.
- El servidor de inferencia es [**llama.cpp**](https://github.com/ggml-org/llama.cpp) (`llama-server`). Descarga los modelos GGUF directamente de Hugging Face.
- La configuración de varias GPUs (`-sm layer`, `-sm tensor`, `GGML_CUDA_P2P`) sigue la
  [guía oficial de multi-GPU de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md).

## Continuación de la HP 805 G9

Este repo también continúa las pruebas de
[llm-local-hp-805-g9](https://github.com/aabenitez/llm-local-hp-805-g9), que se hicieron en una HP Elite SFF 805 G9
con la iGPU Radeon 780M. Se trajo lo siguiente:

- **Los mismos modelos**, con los mismos repos y cuantizaciones: están al final de `modelos.txt`.
- **Las mediciones de la HP**, ahora en `datos/equipos/HP-805G9-780M.json`.
- **`bench_rapido.ps1`**, que repite en la 3090 el comando exacto que se usó en la HP
  (`llama-bench -fa on -p 512 -n 128 -d 0,4096,16384`) y guarda los resultados en el mismo formato.
  Así los números de las dos máquinas se pueden comparar.
- **`index.html`**, la página de gráficos de la HP, ahora con un selector de equipo, una tabla comparativa y un selector de idioma.
  Sirve para GitHub Pages.
- **`servidor/`**, el servidor diario en modo router (`modelos.ini` + `modelos.bat`), adaptado a CUDA y a 24 GB de VRAM.

Los números de `bench_rapido` y los de `bench_windows`/`bench_linux` **no se mezclan**:
el primero mide el motor directo con `llama-bench`, y los otros miden a través del servidor con llama-benchy.

## Compatibilidad

| Componente | Soportado |
|---|---|
| **Sistema operativo** | Linux (bash) y Windows 10/11 (PowerShell 5.1 o 7) |
| **GPU** | 1 o 2x NVIDIA RTX 3090 24 GB, con o sin NVLink. Funciona con otras GPUs NVIDIA ajustando la lista de modelos. |
| **CPU** | Pensado para AMD Ryzen 7 7800X3D (8 núcleos) y Ryzen 9 9950X3D (16 núcleos); sirve cualquier CPU x86-64 |
| **RAM** | 32 o 64 GB DDR5. Los modelos que requieren más RAM se saltan automáticamente. |
| **Requisitos de software** | Driver NVIDIA (`nvidia-smi`), llama.cpp compilado con CUDA, [uv](https://docs.astral.sh/uv/) (`uvx`) y `curl` (en Linux) |
| **Gráficos** | Python 3 con matplotlib (`uv run --with matplotlib ...`) |

## Contenido

| Archivo | Descripción |
|---|---|
| `bench_linux.sh` | Script de benchmark para Linux |
| `bench_windows.ps1` / `bench_windows.bat` | Script de benchmark para Windows. El `.bat` evita tener que cambiar la ExecutionPolicy. |
| `modelos.txt` | Lista editable de modelos, contexto, RAM mínima y flags por modelo |
| `generar_graficos.py` | Genera los gráficos, los CSV y el informe HTML |
| `herramientas/medir.py` | **Medición rápida multiplataforma** (Windows, Linux, macOS; CUDA, ROCm, Vulkan, Metal, SYCL o solo CPU) con `llama-bench`, comparable entre todos los equipos |
| `bench_rapido.ps1` / `bench_rapido.bat` | La versión original para Windows + NVIDIA de la medición rápida; mismos resultados y formato que `medir.py`. Con 2 GPUs mide los modos `1gpu`, `2gpu-layer` y `2gpu-tensor` |
| `datos/equipos/<equipo>.json` | Un archivo por equipo: su ficha (hardware, comando usado, notas) y todas sus mediciones de `bench_rapido` |
| `datos/esquema.json` | Formato de los datos (JSON Schema), con versión |
| `datos/indice.json` | Todos los equipos en un solo archivo, el que lee la página. Se genera solo: no editarlo a mano |
| `datos/traducciones.json` | Traducción de las notas y chips de las fichas al inglés, portugués, alemán, francés, hindi y chino (la página tiene selector de idioma) |
| `herramientas/generar_indice.py` | Valida `datos/equipos/` y arma `datos/indice.json` (GitHub también lo corre en cada push y pull request) |
| `herramientas/equipo_desde_issue.py` | Convierte un issue "Agregar mi equipo" en el archivo del equipo y un pull request (lo usa una GitHub Action) |
| `CONTRIBUTING.md` | Cómo compartir resultados y contribuir |
| `LICENSE` / `LICENSE-DATA` | Licencias: MIT para el código, CC BY 4.0 para los datos |
| `herramientas/test_medir.py` | Pruebas de `medir.py` con salidas de ejemplo de cada backend (GitHub las corre en Linux, macOS y Windows) |
| `index.html` | Página con tablas y gráficos de `datos/` (GitHub Pages) |
| `servidor/` | Servidor diario con todos los modelos y selector en el chat (`modelos.ini`, `modelos.bat`, `descargar-modelos.bat` y sus versiones `.sh`) |
| `LEEME.md` | Guía detallada de instalación, uso, opciones y NVLink |

## Uso rápido

Linux:
```bash
./bench_linux.sh --etiqueta 7800X3D-64GB
```

Windows:
```bat
bench_windows.bat -Etiqueta 9950X3D-64GB
```

Gráficos:
```bash
uv run --with matplotlib generar_graficos.py
```

Medición rápida, comparable entre todos los equipos (cualquier sistema; necesita Python 3.8+ y `llama-bench` de llama.cpp):
```bash
python herramientas/medir.py --listar     # muestra las GPUs detectadas, el id del equipo y los modelos, sin medir
python herramientas/medir.py              # mide los modelos de la HP en la primera GPU
python herramientas/medir.py --solo gpt-oss-20b,lfm2.5-8b-q4 --dispositivo Vulkan0
```

En Windows con NVIDIA, `bench_rapido.bat` hace lo mismo.

Los mismos modelos de la HP con el benchmark completo (llama-benchy):
```bat
bench_windows.bat -Solo "gpt-oss-20b,qwen3-coder-30b-q4,qwen3.6-35b-iq4,gemma4-26b-q4,glm-4.7-flash-q4,lfm2.5-8b-q4,nemotron-nano-9b-q4,qwen2.5-coder-7b-q4,nemotron-9b-opencode-q4,gemma4-e4b-q4,nemotron3.5-lightning-q4"
```

Servidor para el uso diario, con el chat en `http://127.0.0.1:8080`:
```bat
servidor\modelos.bat
```

Con dos GPUs, el script prueba los modos `1gpu`, `2gpu-layer` y `2gpu-tensor` y detecta NVLink automáticamente.
Para comparar con y sin NVLink hay que hacer dos corridas; el paso a paso está en la sección 5 de [LEEME.md](LEEME.md).

## Agregar un equipo

1. Correr `python herramientas/medir.py` en tu PC (o `bench_rapido.bat` en Windows + NVIDIA). Crea o actualiza `datos/equipos/<equipo>.json` y regenera `datos/indice.json`.
2. Revisar la página localmente (sección 6 de [LEEME.md](LEEME.md)).
3. Compartirlo:
   - **Sin git:** pegar el archivo del equipo en el formulario [Agregar mi equipo](https://github.com/aabenitez/local-llm-bench/issues/new?template=nuevo-equipo.yml).
     Un bot lo valida y abre el pull request.
   - **Con git:** abrir un pull request con esos dos archivos. GitHub valida los datos contra `datos/esquema.json`.

Detalles en [CONTRIBUTING.md](CONTRIBUTING.md#español).

Si editás a mano el archivo de un equipo, corré `python herramientas/generar_indice.py` antes de commitear.
`medir.py` funciona con cualquier backend de llama.cpp: CUDA (NVIDIA), ROCm o Vulkan (AMD, Intel, NVIDIA), Metal (Apple) o solo CPU.
Detecta las GPUs con `llama-bench --list-devices`, así que no depende de herramientas del fabricante.
En Linux, la velocidad de la RAM necesita `dmidecode` con permisos de root; sin eso, queda en blanco.

## Qué mide y qué genera

Cada modelo se ejecuta con llama-server y se mide con llama-benchy, con 3 repeticiones por defecto (media ± desviación):

- **Generación (tg, tokens/s):** la velocidad a la que el modelo escribe.
- **Lectura del prompt (pp, tokens/s):** la velocidad de procesamiento de la entrada.
- **Tiempo hasta el primer token (TTFT).**
- Cada medición se repite con **0, 4K y 16K tokens de contexto previo**, y opcionalmente con varios usuarios simultáneos.
- Durante la prueba, `nvidia-smi` registra la **VRAM, el uso, el consumo y la temperatura** de cada GPU, junto con el **tiempo de carga** del modelo.
- También se registran los datos del equipo: CPU, núcleos, RAM, GPUs, driver, topología NVLink/PCIe y versión de llama.cpp.

Resultados en `resultados/<fecha>_<etiqueta>/` y, al generar los gráficos, en `resultados/informe/`:

| Salida | Contenido |
|---|---|
| `informe.html` | Informe en español con tabla de equipos, resumen por modelo y todos los gráficos |
| `resumen.csv` / `resumen_excel.csv` | Datos consolidados; la segunda versión usa `;` y coma decimal para Excel en español |
| 01–03 | Velocidad de generación y de prompt, sin contexto y con contexto largo |
| 04–05 | Mapas de calor de generación y de TTFT según el contexto, por configuración |
| 06 | Degradación: qué porcentaje de su velocidad conserva cada modelo al llenarse el contexto |
| 07 | VRAM utilizada frente a los límites de 24 GB y 48 GB |
| 08 | Eficiencia energética (tokens por julio) |
| 09 | Tiempo de carga |
| 10 | Dispersión VRAM vs. velocidad |
| 11 | Concurrencia (si se midió con varios usuarios) |
| 12–13 | Comparativa porcentual de cada configuración frente a la base |
| 14 | **Efecto de NVLink**, modo por modo (si hay corridas con y sin NVLink) |

## Modelos soportados (lista por defecto)

Todos son GGUF que llama.cpp descarga de Hugging Face. Podés agregar, quitar o cambiar la cuantización en `modelos.txt`.

| Modelo | Cuantización | VRAM aprox. | Requisito |
|---|---|---|---|
| Qwen3 8B | Q4_K_M y Q8_0 | 6–10 GB | 1 GPU |
| Llama 3.1 8B Instruct | Q4_K_M | ~6 GB | 1 GPU |
| Qwen3 14B | Q4_K_M | ~10 GB | 1 GPU |
| gpt-oss-20b | MXFP4 (nativa) | ~13 GB | 1 GPU |
| Mistral Small 3.2 24B Instruct | Q4_K_M | ~16 GB | 1 GPU |
| Gemma 3 27B IT | Q4_K_M | ~20 GB | 1 GPU (caché KV q8_0) |
| Qwen3 32B | Q4_K_M | ~23 GB | 1 GPU (caché KV q8_0) |
| Qwen3 30B-A3B Instruct 2507 (MoE) | Q4_K_M | ~20 GB | 1 GPU |
| Qwen3-Coder 30B-A3B Instruct (MoE) | Q4_K_M | ~20 GB | 1 GPU |
| Qwen3 30B-A3B Instruct 2507 (MoE) | Q8_0 | ~33 GB | Híbrido GPU+CPU con 1 GPU; completo en 2 GPUs |
| gpt-oss-120b (MoE) | MXFP4 (nativa) | ~65 GB | Híbrido GPU+CPU, 64 GB de RAM |
| Llama 3.3 70B Instruct | IQ4_XS | ~38 GB | 2 GPUs |
| Qwen3 32B | Q8_0 | ~35 GB | 2 GPUs |
| Gemma 3 27B IT | Q8_0 | ~29 GB | 2 GPUs |
| GLM-4.5-Air (MoE) | Q4_K_M | ~73 GB | 2 GPUs + CPU, 64 GB de RAM |

Modelos que vienen de la HP 805 G9 (tamaño del archivo medido en la HP):

| Modelo | Cuantización | Archivo | Requisito |
|---|---|---|---|
| LFM2.5-8B-A1B (MoE) | Q4_K_M | 4,8 GiB | 1 GPU |
| Qwen2.5-Coder 7B Instruct | Q4_K_M | 4,4 GiB | 1 GPU |
| Nemotron Nano 9B v2 | Q4_K_M | 6,1 GiB | 1 GPU |
| Nemotron-9B-OpenCode | Q4_K_M | ~5,7 GB | 1 GPU |
| Gemma 4 E4B IT | Q4_K_M | 4,62 GiB | 1 GPU |
| Gemma 4 26B A4B IT (MoE) | UD-Q4_K_M | 15,8 GiB | 1 GPU |
| GLM-4.7-Flash (MoE) | UD-Q4_K_XL | 16,3 GiB | 1 GPU |
| Qwen3.6-35B-A3B (MoE) | IQ4_XS | 17,6 GiB | 1 GPU |
| Nemotron 3.5 Lightning 30B A3B (MoE) | UD-Q4_K_M | 23,5 GiB | 1 GPU, muy justo (pico 24.223 de 24.576 MiB con 32k); `--n-cpu-moe 2` si falta memoria |

gpt-oss-20b y Qwen3-Coder 30B-A3B también se usaron en la HP; están en la tabla de arriba.

Los modelos "híbridos" (`--n-cpu-moe`) dejan parte de los expertos MoE en la CPU y la RAM.
Son los que muestran diferencias entre procesadores y entre configuraciones de memoria.

## Notas

- La primera corrida descarga los modelos: unos 250 GB con la lista completa. El tiempo de carga de esa corrida incluye la descarga.
- El modo `2gpu-tensor` de llama.cpp es experimental: no admite muchos MoE ni caché KV cuantizada.
- Los valores de `--n-cpu-moe` son estimados y conviene ajustarlos a cada equipo.

## Licencia

- **Código** (scripts, herramientas, página): [MIT](LICENSE).
- **Datos** (`datos/`): [CC BY 4.0](LICENSE-DATA). Se pueden reutilizar para cualquier fin, incluso comercial,
  citando *Local LLM Bench (https://github.com/aabenitez/local-llm-bench), de Alcides A. Benitez y colaboradores*.
- Las contribuciones se aceptan con las mismas reglas: código bajo MIT, mediciones bajo CC BY 4.0.
- llama.cpp, llama-benchy y cada modelo mantienen sus propias licencias.
