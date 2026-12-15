"""Tests for LeafLens upload validation, EXIF/RGB handling, and missing-model behavior."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import BASE_DIR, Settings
from backend.main import create_app


def _make_image_bytes(
    img_format: str,
    size: tuple[int, int] = (64, 64),
    mode: str = "RGB",
    color: tuple[int, ...] = (60, 120, 70),
) -> bytes:
    buf = io.BytesIO()
    img = Image.new(mode, size, color)
    img.save(buf, format=img_format)
    return buf.getvalue()


def _make_jpeg_with_exif_orientation(orientation: int = 6) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (80, 40), (47, 93, 58))
    exif = Image.Exif()
    exif[0x0112] = orientation  # Orientation tag
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


@pytest.fixture()
def working_client() -> TestClient:
    settings = Settings(
        model_path=BASE_DIR / "model" / "plant_disease_mobilenet_v3.pth",
        class_names_path=BASE_DIR / "model" / "class_names.json",
        confidence_threshold=0.60,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client


def test_health_reports_loaded_model(working_client: TestClient) -> None:
    response = working_client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_loaded"] is True
    assert payload["status"] == "ready"
    assert payload["model_name"] == "mobilenet_v3_small"
    assert payload["num_classes"] == 38
    assert payload["confidence_threshold"] == 0.60
    assert payload["error"] is None


@pytest.mark.parametrize(
    ("filename", "img_format", "mode", "color"),
    [
        ("leaf.jpg", "JPEG", "RGB", (45, 110, 55)),
        ("leaf.png", "PNG", "RGBA", (45, 110, 55, 255)),
        ("leaf.webp", "WEBP", "RGB", (45, 110, 55)),
        ("leaf.bmp", "BMP", "RGB", (45, 110, 55)),
    ],
)
def test_predict_accepts_valid_formats_and_returns_top_3(
    working_client: TestClient,
    filename: str,
    img_format: str,
    mode: str,
    color: tuple[int, ...],
) -> None:
    image_bytes = _make_image_bytes(img_format, size=(128, 128), mode=mode, color=color)
    response = working_client.post(
        "/api/predict",
        files={"file": (filename, image_bytes, "application/octet-stream")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["predictions"]) == 3
    probs = [p["confidence"] for p in payload["predictions"]]
    assert probs == sorted(probs, reverse=True)
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert "crop" in payload["predictions"][0]
    assert "condition" in payload["predictions"][0]
    assert "screening_notice" in payload


def test_predict_applies_exif_orientation(working_client: TestClient) -> None:
    # 80x40 image with Orientation=6 (Rotate 90 CW / 270 CCW) -> becomes 40x80
    image_bytes = _make_jpeg_with_exif_orientation(orientation=6)
    response = working_client.post(
        "/api/predict",
        files={"file": ("rotated.jpg", image_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["image"]["width"] == 40
    assert payload["image"]["height"] == 80


def test_predict_marks_uncertain_when_below_threshold() -> None:
    settings = Settings(
        model_path=BASE_DIR / "model" / "plant_disease_mobilenet_v3.pth",
        class_names_path=BASE_DIR / "model" / "class_names.json",
        confidence_threshold=0.999999,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        image_bytes = _make_image_bytes("PNG", size=(96, 96))
        response = client.post(
            "/api/predict",
            files={"file": ("leaf.png", image_bytes, "image/png")},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["is_uncertain"] is True
        assert payload["uncertainty_note"]


def test_predict_rejects_empty_file(working_client: TestClient) -> None:
    response = working_client.post(
        "/api/predict",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_predict_rejects_corrupted_image(working_client: TestClient) -> None:
    valid_jpg = _make_image_bytes("JPEG", size=(120, 120))
    truncated = valid_jpg[: len(valid_jpg) // 3]
    response = working_client.post(
        "/api/predict",
        files={"file": ("corrupt.jpg", truncated, "image/jpeg")},
    )
    assert response.status_code in (400, 415)
    assert response.json()["detail"]


def test_predict_rejects_spoofed_extension_non_image(working_client: TestClient) -> None:
    response = working_client.post(
        "/api/predict",
        files={"file": ("fake.jpg", b"not actually an image file", "image/jpeg")},
    )
    assert response.status_code == 415
    assert "not a supported image" in response.json()["detail"].lower()


def test_predict_rejects_unsupported_image_format_even_with_jpg_extension(
    working_client: TestClient,
) -> None:
    gif_bytes = _make_image_bytes("GIF", size=(64, 64))
    response = working_client.post(
        "/api/predict",
        files={"file": ("disguised.jpg", gif_bytes, "image/jpeg")},
    )
    assert response.status_code == 415
    assert "GIF" in response.json()["detail"]


def test_predict_rejects_oversized_file() -> None:
    settings = Settings(
        model_path=BASE_DIR / "model" / "plant_disease_mobilenet_v3.pth",
        class_names_path=BASE_DIR / "model" / "class_names.json",
        confidence_threshold=0.60,
        max_upload_bytes=1024,  # 1 KB limit for fast test
    )
    app = create_app(settings)
    with TestClient(app) as client:
        oversized = _make_image_bytes("BMP", size=(64, 64))
        assert len(oversized) > 1024
        response = client.post(
            "/api/predict",
            files={"file": ("big.bmp", oversized, "image/bmp")},
        )
        assert response.status_code == 413
        assert "limit" in response.json()["detail"].lower()


def test_corrupt_checkpoint_reports_clear_error(tmp_path: Path) -> None:
    bad_ckpt = tmp_path / "corrupt.pth"
    bad_ckpt.write_bytes(b"not a valid pytorch checkpoint")
    settings = Settings(
        model_path=bad_ckpt,
        class_names_path=BASE_DIR / "model" / "class_names.json",
        confidence_threshold=0.60,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["model_loaded"] is False
        assert "failed to load pytorch checkpoint" in health_data["error"].lower()


def test_missing_model_reports_clear_error_in_health_and_predict(tmp_path: Path) -> None:
    missing_model = tmp_path / "does_not_exist.pth"
    settings = Settings(
        model_path=missing_model,
        class_names_path=BASE_DIR / "model" / "class_names.json",
        confidence_threshold=0.60,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["model_loaded"] is False
        assert health_data["status"] == "unavailable"
        assert "not found" in health_data["error"].lower()

        img_bytes = _make_image_bytes("PNG", size=(64, 64))
        predict_resp = client.post(
            "/api/predict",
            files={"file": ("leaf.png", img_bytes, "image/png")},
        )
        assert predict_resp.status_code == 503
        assert "not found" in predict_resp.json()["detail"].lower()


def test_missing_class_names_reports_clear_error(tmp_path: Path) -> None:
    settings = Settings(
        model_path=BASE_DIR / "model" / "plant_disease_mobilenet_v3.pth",
        class_names_path=tmp_path / "missing_classes.json",
        confidence_threshold=0.60,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["model_loaded"] is False
        assert "class names file not found" in health_data["error"].lower()


class _MockAsyncClient:
    """Minimal async httpx replacement for deterministic Ollama unit tests."""

    def __init__(self, handler) -> None:
        self._handler = handler

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get(self, url: str, **_kwargs):
        return self._handler("GET", url, None)

    async def post(self, url: str, json=None, **_kwargs):
        return self._handler("POST", url, json)


def test_health_ollama_ready_and_missing_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def _ok_handler(_method: str, url: str, _body):
        return httpx.Response(
            200,
            json={"models": [{"name": "llama3.2:1b"}]},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(
        "backend.ollama_service.httpx.AsyncClient",
        lambda **_kw: _MockAsyncClient(_ok_handler),
    )
    app = create_app(
        Settings(
            model_path=BASE_DIR / "model" / "plant_disease_mobilenet_v3.pth",
            class_names_path=BASE_DIR / "model" / "class_names.json",
            confidence_threshold=0.60,
            ollama_model="llama3.2:1b",
        )
    )
    with TestClient(app) as client:
        resp = client.get("/api/health/ollama")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ready"
        assert data["ollama_reachable"] is True
        assert data["model_installed"] is True

    app_missing = create_app(
        Settings(
            model_path=BASE_DIR / "model" / "plant_disease_mobilenet_v3.pth",
            class_names_path=BASE_DIR / "model" / "class_names.json",
            confidence_threshold=0.60,
            ollama_model="other-model:7b",
        )
    )
    with TestClient(app_missing) as client:
        resp = client.get("/api/health/ollama")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "unavailable"
        assert data["ollama_reachable"] is True
        assert data["model_installed"] is False


def test_advice_rejects_unrecognised_label(working_client: TestClient) -> None:
    resp = working_client.post(
        "/api/advice",
        json={"label": "Invented___Fake_disease", "confidence": 0.92},
    )
    assert resp.status_code == 400
    assert "unrecognised class label" in resp.json()["detail"].lower()


def test_advice_skips_ollama_for_low_confidence(working_client: TestClient) -> None:
    resp = working_client.post(
        "/api/advice",
        json={"label": "Tomato___Early_blight", "confidence": 0.25},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["mode"] == "low_confidence"
    assert data["sections"] is None


def test_advice_returns_no_guidance_when_entry_missing(tmp_path: Path) -> None:
    guidance_file = tmp_path / "empty_guidance.json"
    guidance_file.write_text("{}", encoding="utf-8")
    app = create_app(
        Settings(
            model_path=BASE_DIR / "model" / "plant_disease_mobilenet_v3.pth",
            class_names_path=BASE_DIR / "model" / "class_names.json",
            confidence_threshold=0.60,
            guidance_path=guidance_file,
        )
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/advice",
            json={"label": "Tomato___Early_blight", "confidence": 0.91},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["mode"] == "no_guidance"
        assert "local agricultural expert" in data["message"].lower()


def test_guidance_file_has_verified_counts_for_all_classes() -> None:
    from backend.guidance import GuidanceStore

    classes = json.loads((BASE_DIR / "model" / "class_names.json").read_text(encoding="utf-8"))
    store = GuidanceStore(BASE_DIR / "backend" / "disease_guidance.json")
    store.load()
    assert store.load_error is None
    for label in classes:
        entry = store.get_entry(label)
        assert entry is not None, f"Missing or invalid guidance counts for {label}"
        assert 6 <= len(entry.what_it_is.split()) <= 40
        assert len(entry.care) == 2
        assert all(6 <= len(p.split()) <= 12 for p in entry.care)
        if not entry.healthy:
            assert 4 <= len(entry.symptoms) <= 6
            assert all(1 <= len(s.split()) <= 3 for s in entry.symptoms)
            assert len(entry.prevention) == 3
            assert all(6 <= len(p.split()) <= 12 for p in entry.prevention)
            assert len(entry.treatment) == 3
            assert all(6 <= len(p.split()) <= 12 for p in entry.treatment)


def test_bilingual_guidance_keeps_reviewed_urdu_paired_and_omits_missing_text() -> None:
    from backend.guidance import GuidanceStore

    store = GuidanceStore(BASE_DIR / "backend" / "disease_guidance.json")
    store.load()

    translated = store.get_entry("Tomato___Early_blight")
    assert translated is not None
    bilingual = translated.as_bilingual_dict()
    assert bilingual["urdu"]["what_it_is"]
    for field in ("symptoms", "prevention", "treatment", "care"):
        assert len(bilingual["english"][field]) == len(bilingual["urdu"][field])

    untranslated = store.get_entry("Apple___Apple_scab")
    assert untranslated is not None
    assert untranslated.as_bilingual_dict()["urdu"] == {}


def test_advice_validates_disease_and_healthy_outputs(
    working_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _chat_handler(_method: str, url: str, body):
        content_str = body["messages"][1]["content"]
        if "healthy" in content_str.lower():
            reply = {
                "what_it_is": "This tomato leaf looks healthy with normal green color and no blight rings.",
                "care": [
                    "Mulch soil cleanly and stake stems for steady airflow.",
                    "Water evenly at the plant base each morning.",
                ],
            }
        else:
            reply = {
                "what_it_is": "Tomato early blight is a common fungal disease living in soil debris that splashes onto lower leaves.",
                "symptoms": [
                    "Dark brown spots",
                    "Target-like rings",
                    "Yellow leaf halos",
                    "Lower leaf drop",
                ],
                "prevention": [
                    "Rotate tomatoes to fresh soil beds each season.",
                    "Mulch beneath stems to stop rain soil splash.",
                    "Stake and prune plants for steady air flow.",
                ],
                "treatment": [
                    "Prune spotted lower leaves carefully in dry weather.",
                    "Discard infected leaves away from garden compost piles.",
                    "Ask an agronomist if spots climb upper stems.",
                ],
                "care": [
                    "Water evenly at roots every morning without splashing.",
                    "Avoid wetting tomato foliage late in the evening.",
                ],
            }
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps(reply)}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(
        "backend.ollama_service.httpx.AsyncClient",
        lambda **_kw: _MockAsyncClient(_chat_handler),
    )

    disease_resp = working_client.post(
        "/api/advice",
        json={"label": "Tomato___Early_blight", "confidence": 0.91},
    )
    assert disease_resp.status_code == 200
    disease_data = disease_resp.json()
    assert disease_data["mode"] == "disease_advice"
    sections = disease_data["sections"]
    assert set(sections.keys()) == {
        "what_it_is",
        "symptoms",
        "prevention",
        "treatment",
        "care",
    }
    assert 4 <= len(sections["symptoms"]) <= 6
    assert len(sections["prevention"]) == 3
    assert len(sections["treatment"]) == 3
    assert len(sections["care"]) == 2
    guidance = disease_data["guidance"]
    assert guidance["english"]["what_it_is"]
    assert len(guidance["english"]["symptoms"]) == len(guidance["urdu"]["symptoms"])
    assert len(guidance["english"]["prevention"]) == len(guidance["urdu"]["prevention"])

    healthy_resp = working_client.post(
        "/api/advice",
        json={"label": "Tomato___healthy", "confidence": 0.95},
    )
    assert healthy_resp.status_code == 200
    healthy_data = healthy_resp.json()
    assert healthy_data["mode"] == "healthy_care_only"
    assert set(healthy_data["sections"].keys()) == {"what_it_is", "care"}
    assert len(healthy_data["sections"]["care"]) == 2
    assert len(healthy_data["guidance"]["english"]["care"]) == len(
        healthy_data["guidance"]["urdu"]["care"]
    )


def test_advice_rejects_bad_counts_or_word_lengths_and_offline_ollama(
    working_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _bad_counts_handler(_method: str, url: str, _body):
        reply = {
            "what_it_is": "Tomato early blight is a common fungal disease living in soil debris.",
            "symptoms": ["Brown spots", "Yellow halos"],  # too few (needs 4..6)
            "prevention": [
                "Rotate tomatoes to fresh soil beds each season.",
                "Mulch beneath stems to stop rain soil splash.",
                "Stake and prune plants for steady air flow.",
            ],
            "treatment": [
                "Prune spotted lower leaves carefully in dry weather.",
                "Discard infected leaves away from garden compost piles.",
                "Ask an agronomist if spots climb upper stems.",
            ],
            "care": [
                "Water evenly at roots every morning without splashing.",
                "Avoid wetting tomato foliage late in the evening.",
            ],
        }
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps(reply)}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(
        "backend.ollama_service.httpx.AsyncClient",
        lambda **_kw: _MockAsyncClient(_bad_counts_handler),
    )
    bad_counts_resp = working_client.post(
        "/api/advice",
        json={"label": "Tomato___Early_blight", "confidence": 0.91},
    )
    assert bad_counts_resp.status_code == 502
    assert "4 to 6" in bad_counts_resp.json()["detail"]

    def _long_point_handler(_method: str, url: str, _body):
        reply = {
            "what_it_is": "Tomato early blight is a common fungal disease living in soil debris.",
            "symptoms": ["Brown spots", "Yellow halos", "Target rings", "Leaf drop"],
            "prevention": [
                "Rotate tomatoes to fresh soil beds each season and also avoid planting any related crops nearby.",  # >12 words
                "Mulch beneath stems to stop rain soil splash.",
                "Stake and prune plants for steady air flow.",
            ],
            "treatment": [
                "Prune spotted lower leaves carefully in dry weather.",
                "Discard infected leaves away from garden compost piles.",
                "Ask an agronomist if spots climb upper stems.",
            ],
            "care": [
                "Water evenly at roots every morning without splashing.",
                "Avoid wetting tomato foliage late in the evening.",
            ],
        }
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps(reply)}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(
        "backend.ollama_service.httpx.AsyncClient",
        lambda **_kw: _MockAsyncClient(_long_point_handler),
    )
    bad_len_resp = working_client.post(
        "/api/advice",
        json={"label": "Tomato___Early_blight", "confidence": 0.91},
    )
    assert bad_len_resp.status_code == 502
    assert "6 to 12 words" in bad_len_resp.json()["detail"]

    def _offline_handler(_method: str, url: str, _body):
        raise httpx.ConnectError("Connection refused", request=httpx.Request("POST", url))

    monkeypatch.setattr(
        "backend.ollama_service.httpx.AsyncClient",
        lambda **_kw: _MockAsyncClient(_offline_handler),
    )
    offline_resp = working_client.post(
        "/api/advice",
        json={"label": "Tomato___Early_blight", "confidence": 0.91},
    )
    assert offline_resp.status_code == 503
    assert "could not reach local ollama" in offline_resp.json()["detail"].lower()
