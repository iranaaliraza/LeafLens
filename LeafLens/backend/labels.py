"""Utilities for formatting trained class labels into plain language."""

from __future__ import annotations

import re


def _clean_segment(text: str) -> str:
    cleaned = text.replace("_", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.replace(" ,", ",")
    return cleaned


def format_class_label(raw_label: str) -> dict[str, str]:
    """Split a PlantVillage-style label into readable crop and condition strings."""
    if "___" in raw_label:
        crop_raw, condition_raw = raw_label.split("___", 1)
        crop = _clean_segment(crop_raw)
        condition = _clean_segment(condition_raw)
        if condition.lower() == "healthy":
            condition = "Healthy leaf"
        return {
            "raw_label": raw_label,
            "crop": crop,
            "condition": condition,
            "display_name": f"{crop} — {condition}",
        }

    readable = _clean_segment(raw_label)
    return {
        "raw_label": raw_label,
        "crop": "Plant specimen",
        "condition": readable,
        "display_name": readable,
    }
