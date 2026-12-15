"""Local Ollama /api/chat client and structured advice validator."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from backend.config import Settings
from backend.guidance import GuidanceEntry

DISEASE_FIELDS = ("what_it_is", "symptoms", "prevention", "treatment", "care")
HEALTHY_FIELDS = ("what_it_is", "care")

MIN_DEFINITION_WORDS = 6
MAX_DEFINITION_WORDS = 40
MIN_SYMPTOMS = 4
MAX_SYMPTOMS = 6
MAX_SYMPTOM_WORDS = 3
PREVENTION_COUNT = 3
TREATMENT_COUNT = 3
CARE_COUNT = 2
MIN_POINT_WORDS = 6
MAX_POINT_WORDS = 12

_DOSAGE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|ml|g|kg|l|oz|tsp|tbsp|ppm)\b",
    flags=re.IGNORECASE,
)
_BANNED_DIAGNOSIS_PHRASES = (
    "i diagnose",
    "we diagnose",
    "my diagnosis",
    "confirmed diagnosis",
    "i have diagnosed",
    "definitely has",
    "100% certain",
)


class OllamaAdviceError(RuntimeError):
    """Raised when Ollama is unreachable, slow, or returns invalid advice."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _model_matches(configured: str, installed_names: list[str]) -> bool:
    target = configured.strip().lower()
    normalized = {name.strip().lower() for name in installed_names if name}
    if target in normalized:
        return True
    if ":" not in target and f"{target}:latest" in normalized:
        return True
    return False


async def check_ollama_health(settings: Settings) -> dict[str, Any]:
    """Check whether local Ollama is reachable and the configured model is installed."""
    timeout = min(settings.ollama_timeout, 5.0)
    tags_url = f"{settings.ollama_url}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(tags_url)
            response.raise_for_status()
            payload = response.json()
    except httpx.TimeoutException:
        return {
            "status": "unavailable",
            "ollama_reachable": False,
            "model_installed": False,
            "ollama_url": settings.ollama_url,
            "model": settings.ollama_model,
            "error": f"Timed out connecting to Ollama at {settings.ollama_url}.",
        }
    except (httpx.HTTPError, ValueError) as exc:
        return {
            "status": "unavailable",
            "ollama_reachable": False,
            "model_installed": False,
            "ollama_url": settings.ollama_url,
            "model": settings.ollama_model,
            "error": f"Ollama is unreachable at {settings.ollama_url}: {exc}",
        }

    models_list = payload.get("models") if isinstance(payload, dict) else None
    installed: list[str] = []
    if isinstance(models_list, list):
        for item in models_list:
            if isinstance(item, dict):
                name = item.get("name") or item.get("model")
                if isinstance(name, str):
                    installed.append(name)

    if not _model_matches(settings.ollama_model, installed):
        return {
            "status": "unavailable",
            "ollama_reachable": True,
            "model_installed": False,
            "ollama_url": settings.ollama_url,
            "model": settings.ollama_model,
            "error": (
                f"Ollama is running, but model '{settings.ollama_model}' is not installed. "
                f"Run: ollama pull {settings.ollama_model}"
            ),
        }

    return {
        "status": "ready",
        "ollama_reachable": True,
        "model_installed": True,
        "ollama_url": settings.ollama_url,
        "model": settings.ollama_model,
        "error": None,
    }


def _build_schema(healthy: bool) -> dict[str, Any]:
    if healthy:
        return {
            "type": "object",
            "properties": {
                "what_it_is": {"type": "string"},
                "care": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": CARE_COUNT,
                    "maxItems": CARE_COUNT,
                },
            },
            "required": list(HEALTHY_FIELDS),
            "additionalProperties": False,
        }

    return {
        "type": "object",
        "properties": {
            "what_it_is": {"type": "string"},
            "symptoms": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": MIN_SYMPTOMS,
                "maxItems": MAX_SYMPTOMS,
            },
            "prevention": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": PREVENTION_COUNT,
                "maxItems": PREVENTION_COUNT,
            },
            "treatment": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": TREATMENT_COUNT,
                "maxItems": TREATMENT_COUNT,
            },
            "care": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": CARE_COUNT,
                "maxItems": CARE_COUNT,
            },
        },
        "required": list(DISEASE_FIELDS),
        "additionalProperties": False,
    }


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _flatten_facts_text(facts: dict[str, Any]) -> str:
    parts: list[str] = []
    for val in facts.values():
        if isinstance(val, str):
            parts.append(val)
        elif isinstance(val, list):
            parts.extend(str(item) for item in val)
    return " ".join(parts).lower()


def _check_safety(text: str, source_dosages: set[str]) -> None:
    lowered = text.lower()
    for phrase in _BANNED_DIAGNOSIS_PHRASES:
        if phrase in lowered:
            raise OllamaAdviceError(
                "Ollama output claimed a confirmed diagnosis, which is not permitted.",
                status_code=502,
            )

    found_dosages = set(_DOSAGE_PATTERN.findall(lowered))
    if not found_dosages.issubset(source_dosages):
        raise OllamaAdviceError(
            "Ollama output introduced unverified chemical dosages.",
            status_code=502,
        )


def _validate_points_list(
    raw_items: Any,
    field: str,
    expected_count: int,
    source_dosages: set[str],
) -> list[str]:
    if not isinstance(raw_items, list) or len(raw_items) != expected_count:
        actual = len(raw_items) if isinstance(raw_items, list) else type(raw_items).__name__
        raise OllamaAdviceError(
            f"Advice section '{field}' must contain exactly {expected_count} points (got {actual}).",
            status_code=502,
        )

    cleaned: list[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            raise OllamaAdviceError(f"Advice section '{field}' contains a non-text item.", status_code=502)
        text = re.sub(r"\s+", " ", item).strip()
        if not text:
            raise OllamaAdviceError(f"Advice section '{field}' contains an empty point.", status_code=502)
        words = text.split()
        if not (MIN_POINT_WORDS <= len(words) <= MAX_POINT_WORDS):
            raise OllamaAdviceError(
                f"Point in '{field}' must be {MIN_POINT_WORDS} to {MAX_POINT_WORDS} words (got {len(words)}).",
                status_code=502,
            )
        _check_safety(text, source_dosages)
        cleaned.append(text)
    return cleaned


def _validate_symptoms(raw_items: Any, source_dosages: set[str]) -> list[str]:
    if not isinstance(raw_items, list) or not (MIN_SYMPTOMS <= len(raw_items) <= MAX_SYMPTOMS):
        actual = len(raw_items) if isinstance(raw_items, list) else type(raw_items).__name__
        raise OllamaAdviceError(
            f"Symptoms must contain {MIN_SYMPTOMS} to {MAX_SYMPTOMS} short names (got {actual}).",
            status_code=502,
        )

    cleaned: list[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            raise OllamaAdviceError("Symptoms list contains a non-text item.", status_code=502)
        text = re.sub(r"\s+", " ", item).strip().rstrip(".")
        if not text:
            raise OllamaAdviceError("Symptoms list contains an empty item.", status_code=502)
        if "." in text or "!" in text or "?" in text:
            raise OllamaAdviceError("Symptoms must be short names, not full sentences.", status_code=502)
        words = text.split()
        if not (1 <= len(words) <= MAX_SYMPTOM_WORDS):
            raise OllamaAdviceError(
                f"Symptom '{text}' must be 1 to {MAX_SYMPTOM_WORDS} words (got {len(words)}).",
                status_code=502,
            )
        _check_safety(text, source_dosages)
        cleaned.append(text)
    return cleaned


def validate_advice_json(
    raw_content: str,
    healthy: bool,
    source_facts: dict[str, Any],
) -> dict[str, Any]:
    """Parse and strictly validate Ollama's structured JSON output."""
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise OllamaAdviceError("Ollama returned an empty response.", status_code=502)

    try:
        parsed: Any = json.loads(_strip_json_fences(raw_content))
    except json.JSONDecodeError as exc:
        raise OllamaAdviceError(f"Ollama returned invalid JSON: {exc}", status_code=502) from exc

    if not isinstance(parsed, dict):
        raise OllamaAdviceError("Ollama response must be a JSON object.", status_code=502)

    source_dosages = set(_DOSAGE_PATTERN.findall(_flatten_facts_text(source_facts)))

    raw_def = parsed.get("what_it_is")
    if not isinstance(raw_def, str):
        raise OllamaAdviceError("Advice section 'what_it_is' is missing or not text.", status_code=502)
    definition = re.sub(r"\s+", " ", raw_def).strip()
    def_words = definition.split()
    if not (MIN_DEFINITION_WORDS <= len(def_words) <= MAX_DEFINITION_WORDS):
        raise OllamaAdviceError(
            f"Definition 'what_it_is' must be {MIN_DEFINITION_WORDS} to {MAX_DEFINITION_WORDS} words (got {len(def_words)}).",
            status_code=502,
        )
    _check_safety(definition, source_dosages)

    care_points = _validate_points_list(parsed.get("care"), "care", CARE_COUNT, source_dosages)
    if healthy:
        return {
            "what_it_is": definition,
            "care": care_points,
        }

    symptoms = _validate_symptoms(parsed.get("symptoms"), source_dosages)
    prevention = _validate_points_list(
        parsed.get("prevention"), "prevention", PREVENTION_COUNT, source_dosages
    )
    treatment = _validate_points_list(
        parsed.get("treatment"), "treatment", TREATMENT_COUNT, source_dosages
    )

    return {
        "what_it_is": definition,
        "symptoms": symptoms,
        "prevention": prevention,
        "treatment": treatment,
        "care": care_points,
    }


async def generate_advice(
    crop: str,
    condition: str,
    entry: GuidanceEntry,
    settings: Settings,
) -> dict[str, Any]:
    """Request structured plain-language advice from local Ollama /api/chat."""
    facts = entry.as_facts_dict()
    schema = _build_schema(entry.healthy)

    if entry.healthy:
        task_instruction = (
            f"The classifier screened a {crop} leaf as '{condition}'. "
            "Arrange ONLY the verified facts below into simple, everyday English JSON.\n"
            "Rules:\n"
            "- what_it_is: easy 2-line definition (12 to 24 words).\n"
            "- care: exactly 2 short points, target 7 to 10 words each (strictly 6 to 12 words).\n"
            "- Stay close to the verified wording. Never invent points or claim you diagnosed the leaf."
        )
    else:
        task_instruction = (
            f"The classifier screened a {crop} leaf as '{condition}'. "
            "Arrange ONLY the verified facts below into simple, everyday English JSON.\n"
            "Rules:\n"
            "- what_it_is: easy 2-line definition (12 to 24 words).\n"
            "- symptoms: 4 to 6 short names of 1 to 3 words each (such as 'Brown spots'), no sentences.\n"
            "- prevention: exactly 3 short points, target 7 to 10 words each (strictly 6 to 12 words).\n"
            "- treatment: exactly 3 short points, target 7 to 10 words each (strictly 6 to 12 words).\n"
            "- care: exactly 2 short points, target 7 to 10 words each (strictly 6 to 12 words).\n"
            "- Use ONLY these facts. Never invent symptoms, treatments, chemicals, dosages, or claim you diagnosed the photo."
        )

    user_prompt = f"{task_instruction}\n\nVerified facts:\n{json.dumps(facts, ensure_ascii=False)}"
    chat_url = f"{settings.ollama_url}/api/chat"
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You format verified plant-clinic guidance into strict JSON for growers. "
                "Follow exact item counts and keep every bullet point strictly between 6 and 12 words."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]

    last_validation_error: OllamaAdviceError | None = None
    for attempt in range(2):
        payload = {
            "model": settings.ollama_model,
            "stream": False,
            "format": schema,
            "options": {"temperature": 0.1},
            "messages": messages,
        }
        try:
            async with httpx.AsyncClient(timeout=settings.ollama_timeout) as client:
                response = await client.post(chat_url, json=payload)
                if response.status_code == 404:
                    raise OllamaAdviceError(
                        f"Ollama model '{settings.ollama_model}' was not found. Run: ollama pull {settings.ollama_model}",
                        status_code=503,
                    )
                response.raise_for_status()
                data = response.json()
        except OllamaAdviceError:
            raise
        except httpx.TimeoutException as exc:
            raise OllamaAdviceError(
                f"Local Ollama timed out after {settings.ollama_timeout:.0f}s while preparing advice.",
                status_code=504,
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaAdviceError(
                f"Could not reach local Ollama at {settings.ollama_url}: {exc}",
                status_code=503,
            ) from exc

        message = data.get("message") if isinstance(data, dict) else None
        raw_content = message.get("content") if isinstance(message, dict) else None
        try:
            sections = validate_advice_json(raw_content, entry.healthy, facts)
            return {
                "mode": "healthy_care_only" if entry.healthy else "disease_advice",
                "model": settings.ollama_model,
                "sections": sections,
            }
        except OllamaAdviceError as exc:
            last_validation_error = exc
            if attempt == 0:
                messages.append({"role": "assistant", "content": str(raw_content or "")})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Validation failed: {exc.message} "
                            "Fix ONLY that and return valid JSON with every point strictly 6 to 10 words "
                            "and every symptom 1 to 3 words."
                        ),
                    }
                )

    assert last_validation_error is not None
    raise last_validation_error
