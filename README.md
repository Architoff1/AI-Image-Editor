# AI image editor (offline edition)

Type the change you want in plain words ("make it evening", "put him in an office"). FLUX.2 klein 4B
edits the photo, and the person's face is kept from the original. Everything runs on your own GPU
machine; no photo leaves it.

This folder holds only code (under 1 MB). The first `./run.sh` fetches what is missing into this
folder. After that, it runs without internet.

## What the machine needs

| Item | Needed |
|---|---|
| Operating system | Linux (tested target: Ubuntu 22.04 / 24.04) |
| GPU | NVIDIA, 12 GB or more (e.g. RTX 3060 12 GB, 4070, 4080, 4090, T4, L4, A-series) |
| Driver | NVIDIA driver recent enough for CUDA 12 (`nvidia-smi` must work) |
| Python | 3.10 to 3.13 with venv (`sudo apt install python3 python3-venv`) |
| Disk | about 25 GB free: model 16 GB, packages 4–6 GB |
| Memory | 16 GB RAM |

## Start

```bash
./run.sh
```

Open http://localhost:8501. The first run downloads about 20 GB: packages into `.venv/`, the model
into `models/`. Later runs start in about a minute, offline.

Other commands:

| Command | What it does |
|---|---|
| `./run.sh --check` | Shows what is present and what is missing. Changes nothing. |
| `./run.sh --fetch` | Downloads everything into this folder and stops. |
| `./run.sh --test` | Runs the built-in tests with a stand-in model; no GPU needed. |
| `./run.sh --lan` | Lets other computers on the network open the page. Set `APP_CODE` first. |

## Machine with no internet at all (air-gapped)

1. On a machine **with** internet, with the **same Linux and Python version** as the GPU machine,
   run `./run.sh --fetch`. Packages go to `wheels/`, the model to `models/`.
2. Copy the whole folder (about 22 GB) to the GPU machine, for example on a USB disk.
3. On the GPU machine, run `./run.sh`. It installs the packages from `wheels/` and starts the page.

## Settings (optional, set before `./run.sh`)

| Variable | Default | Meaning |
|---|---|---|
| `APP_CODE` | empty (no code) | Access code the page asks for |
| `PORT` | 8501 | Web page port |
| `EDIT_LOAD` | `gpu_te4bit` | `gpu_te4bit` fits 12–16 GB GPUs. `gpu` uses full precision and needs a 24 GB GPU. `offload` fits smaller GPUs but is slower. |
| `PYTHON` | `python3` | Which Python creates `.venv/` |

Example: `APP_CODE=lab123 ./run.sh --lan`

## Folder layout

| Path | What |
|---|---|
| `run.sh` | The one command |
| `editor/` | The editor and web page (same code as the Colab notebook) |
| `tools/fetch_models.py` | Checks and downloads the models |
| `tests/` | Tests with a stand-in model |
| `models/` | Filled on first run (not in git) |
| `.venv/`, `wheels/` | Python packages (not in git) |
| `outputs/` | Edited images and the edit log (not in git) |

## Known limits

- Linux and NVIDIA only. Windows, Mac and AMD GPUs are not supported yet.
- The face is kept for photos with clear, mostly frontal faces. Other photo types are still being tested.
- If an instruction is about the face itself (glasses, make-up), the page says so and offers the
  model's own version.

Licences: FLUX.2 klein 4B is Apache-2.0. The YuNet face detector is MIT.
