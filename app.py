"""FastAPI local AI backend exposing chat and image generation endpoints."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import Settings, get_settings
from model_manager import EngineError, ModelManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=40)


class GenerateImageRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1200)
    seed: int | None = Field(default=None, ge=1, le=2_147_483_647)
    avoid_seed: int | None = Field(default=None, ge=1, le=2_147_483_647)


def create_app(
    settings: Settings | None = None,
    model_manager: ModelManager | None = None,
) -> FastAPI:
    """Create and configure the MP-4 Local Backend FastAPI application."""
    cfg = settings or get_settings()
    cfg.generated_dir.mkdir(parents=True, exist_ok=True)

    mgr = model_manager or ModelManager(cfg)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.settings = cfg
        application.state.model_manager = mgr
        try:
            yield
        finally:
            await mgr.shutdown()

    application = FastAPI(title="Andy Warhol Artist Studio Local Backend", lifespan=lifespan)

    @application.exception_handler(EngineError)
    async def _handle_engine_error(_request: Request, exc: EngineError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @application.get("/api/status")
    async def get_status() -> dict:
        return mgr.status_snapshot()

    @application.post("/api/chat")
    async def chat(payload: ChatRequest) -> dict:
        messages = [
            {"role": msg.role, "content": msg.content.strip()} for msg in payload.messages if msg.content.strip()
        ]
        if not messages:
            raise HTTPException(status_code=400, detail="Messages cannot be empty.")
        return await mgr.chat(messages)

    @application.post("/api/images/generate")
    async def generate_image(payload: GenerateImageRequest) -> dict:
        prompt = payload.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="Image prompt cannot be empty.")
        return await mgr.generate_image(
            prompt=prompt,
            seed=payload.seed,
            avoid_seed=payload.avoid_seed,
        )

    @application.post("/api/unload")
    async def unload() -> dict:
        await mgr.unload_all()
        return mgr.status_snapshot()

    application.mount("/generated", StaticFiles(directory=str(cfg.generated_dir)), name="generated")
    return application


app = create_app()
