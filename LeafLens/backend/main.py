"""FastAPI application for LeafLens."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import BASE_DIR, Settings, load_settings
from backend.guidance import GuidanceStore
from backend.labels import format_class_label
from backend.model_loader import ModelSetupError, PlantDiseaseModelService
from backend.ollama_service import (
    OllamaAdviceError,
    check_ollama_health,
    generate_advice,
)
from backend.validation import (
    UploadValidationError,
    read_upload_limited,
    validate_and_decode_image,
)

FRONTEND_DIR = BASE_DIR / "frontend"


class AdviceRequest(BaseModel):
    label: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the LeafLens FastAPI application."""
    resolved_settings = settings or load_settings()
    model_service = PlantDiseaseModelService(resolved_settings)
    guidance_store = GuidanceStore(resolved_settings.guidance_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        model_service.load()
        guidance_store.load()
        yield

    app = FastAPI(
        title="LeafLens API",
        version="1.1.0",
        description="Plant leaf disease screening API backed by MobileNetV3 and local Ollama guidance.",
        lifespan=lifespan,
    )

    app.state.settings = resolved_settings
    app.state.model_service = model_service
    app.state.guidance_store = guidance_store

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        loaded = model_service.loaded
        if model_service.is_ready and loaded is not None:
            return {
                "status": "ready",
                "model_loaded": True,
                "model_name": loaded.model_name,
                "num_classes": len(loaded.classes),
                "image_size": loaded.image_size,
                "confidence_threshold": resolved_settings.confidence_threshold,
                "error": None,
            }

        return {
            "status": "unavailable",
            "model_loaded": False,
            "model_name": None,
            "num_classes": 0,
            "image_size": None,
            "confidence_threshold": resolved_settings.confidence_threshold,
            "error": model_service.load_error or "Model has not been loaded.",
        }

    @app.get("/api/health/ollama")
    async def health_ollama() -> dict[str, Any]:
        return await check_ollama_health(resolved_settings)

    @app.post("/api/predict")
    async def predict(file: UploadFile | None = File(default=None)) -> JSONResponse:
        if not model_service.is_ready:
            raise HTTPException(
                status_code=503,
                detail=model_service.load_error or "Screening model is unavailable.",
            )

        if file is None:
            raise HTTPException(
                status_code=400,
                detail="No image file was provided in the 'file' form field.",
            )

        try:
            raw_bytes = await read_upload_limited(file, resolved_settings.max_upload_bytes)
            validated = validate_and_decode_image(raw_bytes)
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        finally:
            await file.close()

        try:
            result = model_service.predict(validated.image)
        except ModelSetupError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        result["image"] = {
            "format": validated.detected_format,
            "size_bytes": validated.size_bytes,
            "width": validated.image.width,
            "height": validated.image.height,
        }
        return JSONResponse(content=result)

    @app.post("/api/advice")
    async def advice(payload: AdviceRequest) -> JSONResponse:
        loaded = model_service.loaded
        if not model_service.is_ready or loaded is None:
            raise HTTPException(
                status_code=503,
                detail=model_service.load_error or "Screening model is unavailable.",
            )

        if payload.label not in loaded.classes:
            raise HTTPException(
                status_code=400,
                detail="Unrecognised class label. Only labels from the classifier's class list are accepted.",
            )

        formatted = format_class_label(payload.label)

        if payload.confidence < resolved_settings.confidence_threshold:
            return JSONResponse(
                content={
                    "label": payload.label,
                    "crop": formatted["crop"],
                    "condition": formatted["condition"],
                    "mode": "low_confidence",
                    "model": None,
                    "sections": None,
                    "message": (
                        "Confidence is below the screening threshold. "
                        "Take a clearer, closer photo of one leaf in even daylight."
                    ),
                }
            )

        entry = guidance_store.get_entry(payload.label)
        if entry is None:
            return JSONResponse(
                content={
                    "label": payload.label,
                    "crop": formatted["crop"],
                    "condition": formatted["condition"],
                    "mode": "no_guidance",
                    "model": None,
                    "sections": None,
                    "message": (
                        "Reliable advice for this condition is unavailable. "
                        "Please consult a local agricultural expert."
                    ),
                }
            )

        try:
            generated = await generate_advice(
                crop=formatted["crop"],
                condition=formatted["condition"],
                entry=entry,
                settings=resolved_settings,
            )
        except OllamaAdviceError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

        return JSONResponse(
            content={
                "label": payload.label,
                "crop": formatted["crop"],
                "condition": formatted["condition"],
                "mode": generated["mode"],
                "model": generated["model"],
                "sections": generated["sections"],
                "guidance": entry.as_bilingual_dict(),
                "message": None,
            }
        )

    if FRONTEND_DIR.is_dir():
        @app.get("/", include_in_schema=False)
        async def serve_index() -> FileResponse:
            return FileResponse(FRONTEND_DIR / "index.html")

        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    return app


app = create_app()
