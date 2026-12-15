"""Loader and count validator for verified plant disease and care guidance."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GuidanceEntry:
    label: str
    healthy: bool
    what_it_is: str
    care: tuple[str, ...]
    symptoms: tuple[str, ...] = ()
    prevention: tuple[str, ...] = ()
    treatment: tuple[str, ...] = ()
    urdu: dict[str, str | tuple[str, ...]] | None = None

    def as_facts_dict(self) -> dict[str, Any]:
        if self.healthy:
            return {
                "what_it_is": self.what_it_is,
                "care": list(self.care),
            }
        return {
            "what_it_is": self.what_it_is,
            "symptoms": list(self.symptoms),
            "prevention": list(self.prevention),
            "treatment": list(self.treatment),
            "care": list(self.care),
        }

    def as_bilingual_dict(self) -> dict[str, Any]:
        english = self.as_facts_dict()
        urdu = self.urdu or {}
        return {
            "english": english,
            "urdu": {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in urdu.items()
            },
        }


def _clean_list(raw_list: Any) -> list[str]:
    if not isinstance(raw_list, list):
        return []
    return [str(item).strip() for item in raw_list if isinstance(item, str) and item.strip()]


def _has_valid_symptom_lengths(items: list[str]) -> bool:
    return 4 <= len(items) <= 6 and all(1 <= len(item.split()) <= 3 for item in items)


class GuidanceStore:
    """Reads structured disease facts from an editable JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._entries: dict[str, GuidanceEntry] = {}
        self.load_error: str | None = None

    def load(self) -> None:
        self._entries = {}
        self.load_error = None
        if not self.path.exists():
            self.load_error = f"Guidance file not found at '{self.path}'."
            return
        try:
            raw: Any = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self.load_error = f"Could not read guidance file '{self.path}': {exc}"
            return

        if not isinstance(raw, dict):
            self.load_error = f"Guidance file '{self.path}' must contain a JSON object keyed by class label."
            return

        parsed: dict[str, GuidanceEntry] = {}
        for label, item in raw.items():
            if not isinstance(label, str) or not isinstance(item, dict):
                continue
            healthy = bool(item.get("healthy", False))
            what_it_is = str(item.get("what_it_is", "")).strip()
            care = _clean_list(item.get("care"))
            raw_urdu = item.get("urdu")
            urdu: dict[str, str | tuple[str, ...]] = {}
            if isinstance(raw_urdu, dict):
                for field in ("what_it_is", "symptoms", "prevention", "treatment", "care"):
                    english_value = item.get(field)
                    urdu_value = raw_urdu.get(field)
                    if isinstance(english_value, str) and isinstance(urdu_value, str) and urdu_value.strip():
                        urdu[field] = urdu_value.strip()
                    elif isinstance(english_value, list) and isinstance(urdu_value, list):
                        translated = _clean_list(urdu_value)
                        if len(translated) == len(english_value) and len(translated) == len(urdu_value):
                            urdu[field] = tuple(translated)
            if not what_it_is or len(care) != 2:
                continue

            if healthy:
                parsed[label] = GuidanceEntry(
                    label=label,
                    healthy=True,
                    what_it_is=what_it_is,
                    care=tuple(care),
                    urdu=urdu,
                )
            else:
                symptoms = _clean_list(item.get("symptoms"))
                prevention = _clean_list(item.get("prevention"))
                treatment = _clean_list(item.get("treatment"))
                if (
                    _has_valid_symptom_lengths(symptoms)
                    and len(prevention) == 3
                    and len(treatment) == 3
                ):
                    parsed[label] = GuidanceEntry(
                        label=label,
                        healthy=False,
                        what_it_is=what_it_is,
                        symptoms=tuple(symptoms),
                        prevention=tuple(prevention),
                        treatment=tuple(treatment),
                        care=tuple(care),
                        urdu=urdu,
                    )
        self._entries = parsed

    def get_entry(self, label: str) -> GuidanceEntry | None:
        return self._entries.get(label)
