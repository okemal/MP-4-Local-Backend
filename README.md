# MP-4-Local-Backend

FastAPI local AI backend for EE 471 Mini Project #4, selectively adapted from the LightPrompt core modules. It exposes a mutually exclusive GPU pipeline (`llama-server` for chat via Qwen2.5-3B-Instruct Q4_K_M, `sd-cli` for SDXL-Lightning 8-step Q8_0 image generation with the SDXL VAE) with an **Andy Warhol** Pop Art assistant persona. Speech-to-text runs on-device in the Flutter app, so this backend has no STT/transcription or web UI endpoints.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/chat` | Chat completion with Andy Warhol persona |
| `POST` | `/api/images/generate` | Generate SDXL image, returns metadata and `/generated/<file>.png` URL |
| `GET` | `/api/status` | Engine status, image config, and model readiness |
| `POST` | `/api/unload` | Explicitly unload resident models to free VRAM |
| `GET` | `/generated/<file>.png` | Fetch generated PNG bytes |

### `POST /api/chat`

Request:

```json
{"messages": [{"role": "user", "content": "A neon diner at midnight"}]}
```

- 1–40 messages; each `content` 1–4000 characters; `role` is `user` or `assistant`.
- Response: `{"reply": "..." , "model": "qwen2.5-3b-instruct-q4_k_m.gguf"}`

### `POST /api/images/generate`

Request:

```json
{"prompt": "A neon diner at midnight, Andy Warhol Pop Art silkscreen", "seed": null, "avoid_seed": null}
```

- `prompt` 1–1200 characters; optional `seed`/`avoid_seed` in `1..2147483647`.
- Response:

```json
{
  "image_url": "/generated/artwork_<timestamp>_<hex>.png",
  "filename": "artwork_<timestamp>_<hex>.png",
  "prompt": "...",
  "seed": 12345,
  "width": 1024,
  "height": 1024,
  "elapsed_seconds": 42.1
}
```

Fetch the PNG from `GET <localBaseUrl><image_url>`.

### `GET /api/status`

Returns `active_engine`, `busy`, `last_error`, `image_config`, and `models` (`llm`, `sdxl`, `vae` with `name`/`ready`). Errors (`400`/`500`/`502`/`503`/`504`) return `{"detail": "..."}`.

## Configuration

Copy `.env.example` to `.env` (never commit `.env`) and point it at the existing LightPrompt weights — **do not copy model files**:

```dotenv
MODELS_DIR=/home/onatkg/Programming/LightPrompt/models
LLM_MODEL_PATH=/home/onatkg/Programming/LightPrompt/models/qwen2.5-3b-instruct-q4_k_m.gguf
SDXL_MODEL_PATH=/home/onatkg/Programming/LightPrompt/models/sdxl_lightning_8step-q8_0.gguf
SDXL_VAE_PATH=/home/onatkg/Programming/LightPrompt/models/sdxl_vae.safetensors
GENERATED_DIR=generated
```

Other env vars: `LLAMA_HOST`, `LLAMA_PORT`, `SD_WIDTH`, `SD_HEIGHT`, `SD_STEPS`, `SD_CFG_SCALE`, `SD_SAMPLER`, `SD_SCHEDULER`, `SD_OFFLOAD_TO_CPU`, `LLM_IDLE_TIMEOUT_SECONDS`, `LLAMA_SERVER_BIN`, `SD_CLI_BIN`.

## Run

Requires `uv` (Python 3.13), `llama-server`, and `sd-cli` on `PATH` (or configured via env vars).

```bash
uv sync
HOST=0.0.0.0 PORT=8000 ./run.sh
```

`run.sh` defaults to binding `0.0.0.0:8000` so the Android app can connect over LAN (`http://192.168.x.x:8000`). Override with exported `HOST`/`PORT`.

## Tests and linting

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

The LLM and SDXL processes are serialized with an async `_gpu_lock` so they never run concurrently on the 6 GB VRAM host.

## Selective reuse from LightPrompt

Adapted: `config.py`, `model_manager.py` (GPU lock and process lifecycle; STT/whisper fields removed, Andy Warhol persona), `app.py` (STT/transcribe/static/UI removed), tests, tooling configs, and `run.sh`.

Omitted: `speech_service.py`, `/api/transcribe`, `/static` UI assets, `download_models.py`, `models/`, `generated/`, and `.env`.
