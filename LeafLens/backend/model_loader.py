"""Checkpoint loading, preprocessing pipeline, and inference service."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from backend.config import Settings
from backend.labels import format_class_label


class ModelSetupError(RuntimeError):
    """Raised when the model checkpoint or class names cannot be loaded cleanly."""


@dataclass
class LoadedModel:
    model: nn.Module
    model_name: str
    classes: list[str]
    image_size: int
    mean: list[float]
    std: list[float]
    transform: transforms.Compose
    device: torch.device


class PlantDiseaseModelService:
    """Loads the trained MobileNetV3 model once at startup and serves predictions."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.loaded: LoadedModel | None = None
        self.load_error: str | None = None

    def load(self) -> None:
        """Attempt to load the model checkpoint and class names; record error on failure."""
        self.loaded = None
        self.load_error = None
        try:
            self.loaded = self._load_internal()
        except ModelSetupError as exc:
            self.load_error = str(exc)
        except Exception as exc:  # noqa: BLE001 - surface unexpected load failures cleanly
            self.load_error = f"Unexpected error loading model: {exc}"

    @property
    def is_ready(self) -> bool:
        return self.loaded is not None and self.load_error is None

    def _load_class_names(self, path: Path) -> list[str]:
        if not path.exists():
            raise ModelSetupError(
                f"Class names file not found at '{path}'. Set CLASS_NAMES_PATH or add the file."
            )
        if not path.is_file():
            raise ModelSetupError(f"CLASS_NAMES_PATH '{path}' is not a file.")

        try:
            raw_text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ModelSetupError(f"Could not read class names file '{path}': {exc}") from exc

        if path.suffix.lower() == ".json":
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise ModelSetupError(f"Invalid JSON in class names file '{path}': {exc}") from exc
            if not isinstance(parsed, list) or not all(isinstance(x, str) and x.strip() for x in parsed):
                raise ModelSetupError(
                    f"Class names file '{path}' must contain a JSON array of non-empty strings."
                )
            return [x.strip() for x in parsed]

        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        if not lines:
            raise ModelSetupError(f"Class names file '{path}' is empty.")
        return lines

    def _build_architecture(self, model_name: str, num_classes: int) -> nn.Module:
        normalized = model_name.strip().lower()
        if normalized == "mobilenet_v3_small":
            model = models.mobilenet_v3_small(weights=None)
        elif normalized == "mobilenet_v3_large":
            model = models.mobilenet_v3_large(weights=None)
        else:
            raise ModelSetupError(
                f"Unsupported MobileNetV3 variant '{model_name}'. Expected 'mobilenet_v3_small' or 'mobilenet_v3_large'."
            )

        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model

    def _load_internal(self) -> LoadedModel:
        model_path = self.settings.model_path
        if not model_path.exists():
            raise ModelSetupError(
                f"Model checkpoint not found at '{model_path}'. Place the trained .pth checkpoint there or set MODEL_PATH."
            )
        if not model_path.is_file():
            raise ModelSetupError(f"MODEL_PATH '{model_path}' is not a file.")
        if model_path.stat().st_size == 0:
            raise ModelSetupError(f"Model checkpoint '{model_path}' is empty (0 bytes).")

        classes = self._load_class_names(self.settings.class_names_path)

        device = torch.device("cpu")
        try:
            checkpoint: Any = torch.load(model_path, map_location=device, weights_only=True)
        except Exception as exc:  # noqa: BLE001
            raise ModelSetupError(
                f"Failed to load PyTorch checkpoint '{model_path}': {exc}"
            ) from exc

        if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
            raise ModelSetupError(
                f"Checkpoint '{model_path}' does not contain the expected 'state_dict' metadata dictionary."
            )

        model_name = checkpoint.get("model_name")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ModelSetupError(
                f"Checkpoint '{model_path}' is missing 'model_name' metadata."
            )

        ckpt_classes = checkpoint.get("classes")
        if isinstance(ckpt_classes, list) and ckpt_classes != classes:
            raise ModelSetupError(
                "Class names in CLASS_NAMES_PATH do not match the ordered 'classes' list inside the checkpoint."
            )

        image_size = checkpoint.get("image_size")
        mean = checkpoint.get("mean")
        std = checkpoint.get("std")
        if not isinstance(image_size, int) or image_size <= 0:
            raise ModelSetupError(f"Checkpoint '{model_path}' has invalid 'image_size': {image_size!r}.")
        if (
            not isinstance(mean, list)
            or len(mean) != 3
            or not all(isinstance(v, (int, float)) for v in mean)
        ):
            raise ModelSetupError(f"Checkpoint '{model_path}' has invalid normalization 'mean': {mean!r}.")
        if (
            not isinstance(std, list)
            or len(std) != 3
            or not all(isinstance(v, (int, float)) and v > 0 for v in std)
        ):
            raise ModelSetupError(f"Checkpoint '{model_path}' has invalid normalization 'std': {std!r}.")

        state_dict = checkpoint["state_dict"]
        if not isinstance(state_dict, dict):
            raise ModelSetupError(f"Checkpoint '{model_path}' has invalid 'state_dict' type.")

        # Verify output head size matches class count before loading weights
        classifier_weight = state_dict.get("classifier.3.weight")
        if classifier_weight is not None and classifier_weight.shape[0] != len(classes):
            raise ModelSetupError(
                f"Model output dimension ({classifier_weight.shape[0]}) does not match class count ({len(classes)})."
            )

        model = self._build_architecture(model_name, num_classes=len(classes))
        try:
            model.load_state_dict(state_dict, strict=True)
        except Exception as exc:  # noqa: BLE001
            raise ModelSetupError(f"Checkpoint weights do not match '{model_name}': {exc}") from exc

        model.to(device)
        model.eval()

        resize_size = int(round(image_size * 256 / 224))
        transform = transforms.Compose(
            [
                transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[float(x) for x in mean], std=[float(x) for x in std]),
            ]
        )

        return LoadedModel(
            model=model,
            model_name=model_name,
            classes=classes,
            image_size=image_size,
            mean=[float(x) for x in mean],
            std=[float(x) for x in std],
            transform=transform,
            device=device,
        )

    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Run inference on a validated RGB PIL image and return top predictions."""
        if not self.is_ready or self.loaded is None:
            raise ModelSetupError(self.load_error or "Model is not loaded.")

        tensor = self.loaded.transform(image).unsqueeze(0).to(self.loaded.device)
        with torch.inference_mode():
            logits = self.loaded.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        k = min(self.settings.top_k, len(self.loaded.classes))
        top_probs, top_indices = torch.topk(probabilities, k=k)

        predictions: list[dict[str, Any]] = []
        for prob_tensor, idx_tensor in zip(top_probs, top_indices):
            idx = int(idx_tensor.item())
            confidence = round(float(prob_tensor.item()), 6)
            formatted = format_class_label(self.loaded.classes[idx])
            predictions.append(
                {
                    "rank": len(predictions) + 1,
                    "raw_label": formatted["raw_label"],
                    "crop": formatted["crop"],
                    "condition": formatted["condition"],
                    "display_name": formatted["display_name"],
                    "confidence": confidence,
                }
            )

        top_confidence = predictions[0]["confidence"] if predictions else 0.0
        threshold = self.settings.confidence_threshold
        is_uncertain = top_confidence < threshold

        return {
            "predictions": predictions,
            "confidence_threshold": threshold,
            "is_uncertain": is_uncertain,
            "uncertainty_note": (
                f"Confidence ({top_confidence * 100:.1f}%) is below the {threshold * 100:.0f}% threshold. "
                "Take a clearer, closer photo of one leaf in even daylight."
                if is_uncertain
                else None
            ),
            "screening_notice": (
                "Screening aid only, not a confirmed diagnosis. Inspect nearby plants and consult an agronomist before treatment."
            ),
        }
