"""Image upload reading and content validation."""

from __future__ import annotations

import io
from dataclasses import dataclass

from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
FORMAT_LABELS = {
    "JPEG": "JPG/JPEG",
    "PNG": "PNG",
    "WEBP": "WEBP",
    "BMP": "BMP",
}

# Guard against decompression bombs (100 megapixels max)
Image.MAX_IMAGE_PIXELS = 100_000_000


class UploadValidationError(Exception):
    """Raised when an uploaded file fails validation."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class ValidatedImage:
    image: Image.Image
    detected_format: str
    size_bytes: int


async def read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file incrementally without exceeding max_bytes + 1."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 256 * 1024

    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            limit_label = (
                f"{max_bytes // (1024 * 1024)} MB"
                if max_bytes >= 1024 * 1024
                else f"{max_bytes} bytes"
            )
            raise UploadValidationError(
                f"File exceeds the {limit_label} size limit.",
                status_code=413,
            )
        chunks.append(chunk)

    data = b"".join(chunks)
    if not data:
        raise UploadValidationError(
            "Uploaded file is empty. Please choose a JPG, PNG, WEBP, or BMP leaf photo.",
            status_code=400,
        )
    return data


def validate_and_decode_image(data: bytes) -> ValidatedImage:
    """Validate image file contents via Pillow, normalize EXIF orientation, and convert to RGB."""
    try:
        with Image.open(io.BytesIO(data)) as probe:
            detected_format = (probe.format or "").upper()
            probe.verify()
    except Image.DecompressionBombError as exc:
        raise UploadValidationError(
            "Image dimensions are too large to process safely.",
            status_code=413,
        ) from exc
    except UnidentifiedImageError as exc:
        raise UploadValidationError(
            "File contents are not a supported image. Upload a valid JPG, JPEG, PNG, WEBP, or BMP photo.",
            status_code=415,
        ) from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise UploadValidationError(
            "Image file appears corrupted or incomplete and could not be read.",
            status_code=400,
        ) from exc

    if detected_format not in ALLOWED_IMAGE_FORMATS:
        found = detected_format or "unknown"
        raise UploadValidationError(
            f"Unsupported image format ({found}). Accepted formats: JPG, JPEG, PNG, WEBP, BMP.",
            status_code=415,
        )

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            oriented = ImageOps.exif_transpose(img)
            rgb_image = oriented.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise UploadValidationError(
            "Image dimensions are too large to process safely.",
            status_code=413,
        ) from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise UploadValidationError(
            "Image data is corrupted and could not be decoded.",
            status_code=400,
        ) from exc

    return ValidatedImage(
        image=rgb_image,
        detected_format=FORMAT_LABELS.get(detected_format, detected_format),
        size_bytes=len(data),
    )
