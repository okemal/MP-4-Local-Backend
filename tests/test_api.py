"""FastAPI endpoint validation and integration tests using test doubles."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import create_app
from config import Settings


class _StubModelManager:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.unload_called = False

    def status_snapshot(self) -> dict:
        return {
            "active_engine": "idle",
            "busy": False,
            "last_error": None,
            "image_config": {
                "width": self._settings.sd_width,
                "height": self._settings.sd_height,
                "steps": self._settings.sd_steps,
                "cfg_scale": self._settings.sd_cfg_scale,
            },
            "models": {
                "llm": {"name": "qwen.gguf", "ready": True},
                "sdxl": {"name": "sdxl.gguf", "ready": True},
                "vae": {"name": "sdxl_vae.safetensors", "ready": True},
            },
        }

    async def chat(self, messages: list[dict[str, str]]) -> dict:
        return {"reply": f"Prompt for: {messages[-1]['content']}", "model": "qwen.gguf"}

    async def generate_image(self, prompt: str, seed=None, avoid_seed=None) -> dict:
        return {
            "image_url": "/generated/test.png",
            "filename": "test.png",
            "prompt": prompt,
            "seed": seed or 12345,
            "width": self._settings.sd_width,
            "height": self._settings.sd_height,
            "elapsed_seconds": 1.2,
        }

    async def unload_all(self) -> None:
        self.unload_called = True

    async def shutdown(self) -> None:
        return None


def _make_client(tmp_path: Path) -> tuple[TestClient, _StubModelManager]:
    settings = Settings(
        base_dir=tmp_path,
        models_dir=tmp_path / "models",
        generated_dir=tmp_path / "generated",
        llm_model_path=tmp_path / "models" / "qwen.gguf",
        sdxl_model_path=tmp_path / "models" / "sdxl.gguf",
        sdxl_vae_path=tmp_path / "models" / "vae.safetensors",
        llama_server_bin="llama-server",
        sd_cli_bin="sd-cli",
        llama_host="127.0.0.1",
        llama_port=18081,
        sd_width=1024,
        sd_height=1024,
        sd_steps=8,
        sd_cfg_scale=1.0,
        sd_sampler="euler",
        sd_scheduler="sgm_uniform",
        sd_offload_to_cpu=True,
        llm_idle_timeout_seconds=300,
    )
    mgr = _StubModelManager(settings)
    app = create_app(settings=settings, model_manager=mgr)  # type: ignore[arg-type]
    return TestClient(app), mgr


def test_status_contract(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    with client:
        response = client.get("/api/status")
        assert response.status_code == 200
        payload = response.json()
        assert payload["active_engine"] == "idle"
        assert payload["busy"] is False
        assert payload["last_error"] is None
        assert "image_config" in payload
        assert "models" in payload
        assert set(payload["models"]) == {"llm", "sdxl", "vae"}
        assert "speech_loaded" not in payload
        assert "whisper" not in payload["models"]


def test_chat_validation_and_success(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    with client:
        bad = client.post("/api/chat", json={"messages": [{"role": "user", "content": "   "}]})
        assert bad.status_code == 400
        assert isinstance(bad.json()["detail"], str)

        ok = client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "A lighthouse in fog"}]},
        )
        assert ok.status_code == 200
        assert ok.json()["reply"] == "Prompt for: A lighthouse in fog"
        assert ok.json()["model"] == "qwen.gguf"


def test_generate_image_validation_success_and_serving(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    with client:
        bad = client.post("/api/images/generate", json={"prompt": "   "})
        assert bad.status_code == 400
        assert isinstance(bad.json()["detail"], str)

        ok = client.post("/api/images/generate", json={"prompt": "Golden sunset lake"})
        assert ok.status_code == 200
        payload = ok.json()
        assert payload["image_url"] == "/generated/test.png"
        assert payload["prompt"] == "Golden sunset lake"

        (tmp_path / "generated" / "test.png").write_bytes(b"\x89PNG\r\n\x1a\nfake-png")
        served = client.get("/generated/test.png")
        assert served.status_code == 200
        assert served.content == b"\x89PNG\r\n\x1a\nfake-png"


def test_unload(tmp_path: Path) -> None:
    client, mgr = _make_client(tmp_path)
    with client:
        response = client.post("/api/unload")
        assert response.status_code == 200
        assert mgr.unload_called is True
        assert response.json()["active_engine"] == "idle"
