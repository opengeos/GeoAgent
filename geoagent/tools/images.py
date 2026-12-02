"""Image generation tools for GeoAgent."""

from __future__ import annotations

import base64
import binascii
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from geoagent.core.decorators import geo_tool

DEFAULT_IMAGE_MODEL = "gpt-image-2"
FALLBACK_IMAGE_MODEL = "gpt-image-1"
DEFAULT_IMAGE_SIZE = "1024x1024"
DEFAULT_IMAGE_QUALITY = "low"
DEFAULT_IMAGE_TIMEOUT = 180.0
SUPPORTED_IMAGE_SIZES = {"1024x1024", "1024x1536", "1536x1024", "auto"}
SUPPORTED_IMAGE_QUALITIES = {"low", "medium", "high", "auto"}

MINIMAX_DEFAULT_IMAGE_MODEL = "image-01"
MINIMAX_H3_MODELS = {"MiniMax-H3-Image", "MiniMax-H3-Image-Highspeed"}
MINIMAX_IMAGE_MODELS = {"image-01", "image-01-live"} | MINIMAX_H3_MODELS
# The H3 endpoint waits up to 600 s server-side and recommends a client timeout
# of at least that long; used unless GEOAGENT_IMAGE_TIMEOUT is set explicitly.
MINIMAX_H3_DEFAULT_TIMEOUT = 600.0
MINIMAX_H3_ENDPOINTS = {
    "global_en": "https://api.minimax.io/v1/images/generations",
    "cn_zh": "https://api.minimax.cn/v1/images/generations",
}
MINIMAX_IMAGE_ENDPOINTS = {
    "global_en": "https://api.minimax.io/v1/image_generation",
    "cn_zh": "https://api.minimaxi.com/v1/image_generation",
}
MINIMAX_DEFAULT_REGION = "global_en"
MINIMAX_ASPECT_RATIOS = {
    "1:1",
    "16:9",
    "4:3",
    "3:2",
    "2:3",
    "3:4",
    "9:16",
    "21:9",
}
MINIMAX_RESPONSE_FORMATS = {"url", "base64"}
MINIMAX_DEFAULT_RESPONSE_FORMAT = "url"
MINIMAX_MIN_DIMENSION = 512
MINIMAX_MAX_DIMENSION = 2048
MINIMAX_MAX_IMAGES = 9
# MiniMax returns JPEG bytes for ``response_format="base64"``.
MINIMAX_DEFAULT_IMAGE_FORMAT = ("jpg", "image/jpeg")

IMAGE_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "png", "image/png"),
    (b"\xff\xd8\xff", "jpg", "image/jpeg"),
    (b"GIF87a", "gif", "image/gif"),
    (b"GIF89a", "gif", "image/gif"),
)


def _output_dir(output_dir: str | None = None) -> Path:
    """Return the directory used for generated image files."""
    path = Path(
        output_dir or os.environ.get("GEOAGENT_IMAGE_OUTPUT_DIR", "")
    ).expanduser()
    if not str(path).strip() or str(path) == ".":
        path = Path(tempfile.gettempdir()) / "geoagent_images"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_unique_image(
    out_dir: Path, stem: str, index: int, extension: str, image_bytes: bytes
) -> Path:
    """Write image bytes to a new file that never replaces an existing one.

    Args:
        out_dir: Directory to write the image into.
        stem: Filename stem derived from the prompt.
        index: One-based position of the image in its batch.
        extension: File extension without the leading dot.
        image_bytes: Encoded image data.

    Returns:
        The path of the file that was created.

    Raises:
        OSError: If the file cannot be created or written.
    """
    base = f"{stem}-{time.strftime('%Y%m%d-%H%M%S')}-{index}"
    attempt = 0
    while True:
        name = base if attempt == 0 else f"{base}-{attempt}"
        path = out_dir / f"{name}.{extension}"
        try:
            f = open(path, "xb")
        except FileExistsError:
            attempt += 1
            continue
        try:
            with f:
                f.write(image_bytes)
        except OSError:
            path.unlink(missing_ok=True)
            raise
        return path


def _is_ascii_int(value: str) -> bool:
    """Return whether ``value`` is a non-empty run of ASCII digits.

    Args:
        value: Text to check.

    Returns:
        True when ``int(value)`` is safe and the text holds only 0-9.
    """
    return value.isascii() and value.isdecimal()


def _h3_ratio_ok(width: int, height: int) -> bool:
    """Return whether ``width:height`` lies within H3's 1:3 to 3:1 range.

    Args:
        width: Positive width component.
        height: Positive height component.

    Returns:
        True when the ratio is between 1:3 and 3:1 inclusive.
    """
    return width * 3 >= height and height * 3 >= width


def _h3_shape_error(size: str, aspect_ratio: str) -> str:
    """Return an error message for an invalid H3 size or aspect ratio.

    Args:
        size: ``auto`` or ``WIDTHxHEIGHT``; ignored when ``aspect_ratio`` is set.
        aspect_ratio: Empty, ``auto`` or ``X:Y`` with X and Y from 1 to 300.

    Returns:
        An error message, or an empty string when the values are valid.
    """
    if aspect_ratio:
        if aspect_ratio == "auto":
            return ""
        parts = aspect_ratio.split(":")
        if (
            len(parts) == 2
            and all(_is_ascii_int(p) and 1 <= int(p) <= 300 for p in parts)
            and _h3_ratio_ok(int(parts[0]), int(parts[1]))
        ):
            return ""
        return (
            "H3 aspect_ratio must be auto or X:Y with X and Y from 1 to 300 "
            "and a ratio between 1:3 and 3:1."
        )
    if not size or size == "auto":
        return ""
    parts = size.lower().split("x")
    if len(parts) == 2 and all(_is_ascii_int(p) and int(p) > 0 for p in parts):
        width, height = int(parts[0]), int(parts[1])
        if 655_360 <= width * height <= 20_000_000 and _h3_ratio_ok(width, height):
            return ""
    return (
        "H3 size must be auto or WIDTHxHEIGHT with 655360-20000000 pixels "
        "and an aspect ratio between 1:3 and 3:1."
    )


def _safe_image_stem(value: str | None = None) -> str:
    """Return a compact filesystem-safe image filename stem."""
    text = "".join(ch if ch.isalnum() else "_" for ch in str(value or "").lower())
    text = "_".join(part for part in text.split("_") if part)
    if not text:
        text = "geoagent_image"
    return text[:60]


def _image_format(image_bytes: bytes, default: tuple[str, str]) -> tuple[str, str]:
    """Return the ``(extension, mime_type)`` implied by the image bytes."""
    for signature, extension, mime_type in IMAGE_SIGNATURES:
        if image_bytes.startswith(signature):
            return extension, mime_type
    if image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "webp", "image/webp"
    return default


def _response_data_items(response: Any) -> list[Any]:
    """Return image data items from an OpenAI response object or dict."""
    if isinstance(response, dict):
        data = response.get("data", [])
    else:
        data = getattr(response, "data", [])
    return list(data or [])


def _item_value(item: Any, key: str) -> Any:
    """Read a field from a response item object or dict."""
    if isinstance(item, dict):
        return item.get(key)
    return getattr(item, key, None)


def _is_image_model_permission_error(exc: Exception) -> bool:
    """Return True when an OpenAI image model is unavailable for the org."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in text
        for marker in (
            "permissiondenied",
            "permission denied",
            "not verified",
            "organization is not verified",
            "403",
        )
    )


def _image_timeout(default: float = DEFAULT_IMAGE_TIMEOUT) -> float:
    """Return the image-generation request timeout in seconds.

    Args:
        default: Timeout used when ``GEOAGENT_IMAGE_TIMEOUT`` is unset,
            not a number, or not positive.

    Returns:
        The configured timeout, or ``default``.
    """
    raw = os.environ.get("GEOAGENT_IMAGE_TIMEOUT", "").strip()
    if not raw:
        return default
    try:
        timeout = float(raw)
    except ValueError:
        return default
    return timeout if timeout > 0 else default


def _generate_openai_image(
    client: Any,
    *,
    model: str,
    prompt: str,
    size: str,
    quality: str,
) -> Any:
    """Call the OpenAI image generation endpoint."""
    return client.images.generate(
        model=model,
        prompt=prompt,
        size=size,
        quality=quality,
        n=1,
    )


def _minimax_image_enabled() -> bool:
    """Return True when a MiniMax API key is configured."""
    return bool(os.environ.get("MINIMAX_API_KEY", "").strip())


def _minimax_image_endpoint(model: str) -> str:
    """Return the MiniMax image generation endpoint for the active region."""
    override = (
        "MINIMAX_H3_IMAGE_ENDPOINT"
        if model in MINIMAX_H3_MODELS
        else "MINIMAX_IMAGE_ENDPOINT"
    )
    explicit = os.environ.get(override, "").strip()
    if explicit and urllib.parse.urlparse(explicit).scheme in ("http", "https"):
        return explicit
    region = os.environ.get("MINIMAX_API_REGION", "").strip().lower()
    endpoints = (
        MINIMAX_H3_ENDPOINTS if model in MINIMAX_H3_MODELS else MINIMAX_IMAGE_ENDPOINTS
    )
    return endpoints.get(region, endpoints[MINIMAX_DEFAULT_REGION])


def _minimax_image_model(model: str) -> str:
    """Resolve the MiniMax image model from the argument or environment."""
    requested = str(model or "").strip()
    if requested in MINIMAX_IMAGE_MODELS:
        return requested
    configured = os.environ.get("GEOAGENT_IMAGE_MODEL", "").strip()
    if configured in MINIMAX_IMAGE_MODELS:
        return configured
    return MINIMAX_DEFAULT_IMAGE_MODEL


def _minimax_response_format(response_format: str, h3: bool) -> str:
    """Resolve the MiniMax response format (``url`` or ``base64``)."""
    requested = str(response_format or "").strip().lower()
    formats = (
        MINIMAX_RESPONSE_FORMATS | {"b64_json"} if h3 else MINIMAX_RESPONSE_FORMATS
    )
    if requested in formats:
        return requested
    configured = os.environ.get("MINIMAX_IMAGE_RESPONSE_FORMAT", "").strip().lower()
    if configured in formats:
        return configured
    return MINIMAX_DEFAULT_RESPONSE_FORMAT


def _minimax_dimensions(size: str) -> tuple[int, int] | None:
    """Parse a ``WIDTHxHEIGHT`` string into MiniMax-compatible dimensions."""
    text = str(size or "").strip().lower()
    if "x" not in text:
        return None
    width_text, _, height_text = text.partition("x")
    try:
        width = int(width_text)
        height = int(height_text)
    except ValueError:
        return None
    for value in (width, height):
        if (
            value < MINIMAX_MIN_DIMENSION
            or value > MINIMAX_MAX_DIMENSION
            or value % 8 != 0
        ):
            return None
    return width, height


def _minimax_status_code(base_resp: Any) -> Any:
    """Read ``base_resp.status_code`` from the MiniMax response."""
    if isinstance(base_resp, dict):
        return base_resp.get("status_code")
    return getattr(base_resp, "status_code", None)


def _post_minimax_image(
    endpoint: str, api_key: str, payload: dict[str, Any], timeout: float
) -> bytes:
    """POST a JSON payload to the MiniMax image endpoint and return the body."""
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace").strip()
        raise urllib.error.URLError(f"HTTP {exc.code}: {detail or exc.reason}") from exc


def _generate_minimax_image(
    *,
    prompt: str,
    size: str,
    model: str,
    output_dir: str,
    aspect_ratio: str,
    response_format: str,
    seed: int,
    n: int,
    prompt_optimizer: bool,
    subject_reference: str,
) -> dict[str, Any]:
    """Generate an image with the MiniMax image generation endpoint."""
    api_key = os.environ.get("MINIMAX_API_KEY", "").strip()
    resolved_model = _minimax_image_model(model)
    endpoint = _minimax_image_endpoint(resolved_model)
    h3 = resolved_model in MINIMAX_H3_MODELS
    fmt = _minimax_response_format(response_format, h3)
    timeout = _image_timeout()

    payload: dict[str, Any] = {
        "model": resolved_model,
        "prompt": prompt,
        "response_format": fmt,
        "n": n,
    }
    ratio = str(aspect_ratio or "").strip()
    if h3:
        if seed or subject_reference:
            return {
                "success": False,
                "model": resolved_model,
                "error": "H3 text-to-image does not accept seed or subject_reference.",
            }
        if type(n) is not int or not 1 <= n <= 10:
            return {
                "success": False,
                "model": resolved_model,
                "error": "H3 image count must be between 1 and 10.",
            }
        h3_size = str(size or "").strip().lower()
        shape_error = _h3_shape_error(h3_size, ratio)
        if shape_error:
            return {"success": False, "model": resolved_model, "error": shape_error}
        if fmt == "base64":
            payload["response_format"] = "b64_json"
        if ratio:
            payload["aspect_ratio"] = ratio
        else:
            payload["size"] = h3_size or "auto"
        timeout = _image_timeout(MINIMAX_H3_DEFAULT_TIMEOUT)
    else:
        if not isinstance(n, int) or not 1 <= n <= MINIMAX_MAX_IMAGES:
            payload["n"] = 1
        if ratio in MINIMAX_ASPECT_RATIOS:
            payload["aspect_ratio"] = ratio
        else:
            dimensions = _minimax_dimensions(size)
            if dimensions is not None:
                payload["width"], payload["height"] = dimensions
        if isinstance(seed, int) and seed > 0:
            payload["seed"] = seed
        if prompt_optimizer:
            payload["prompt_optimizer"] = True
        reference = str(subject_reference or "").strip()
        if reference:
            payload["subject_reference"] = [
                {"type": "character", "image_file": reference}
            ]

    try:
        raw = _post_minimax_image(endpoint, api_key, payload, timeout)
    except (urllib.error.URLError, OSError) as exc:
        return {
            "success": False,
            "error": (
                f"Image generation request failed with {resolved_model} "
                f"within {timeout:g}s: {exc}"
            ),
            "model": resolved_model,
            "timeout": timeout,
        }

    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        return {
            "success": False,
            "error": f"The image API returned an unreadable response: {exc}",
            "model": resolved_model,
        }

    if not isinstance(data, dict):
        return {
            "success": False,
            "error": "Invalid image response object.",
            "model": resolved_model,
        }
    if h3:
        items = data.get("data")
        if not isinstance(items, list):
            return {
                "success": False,
                "error": "Missing H3 image response data.",
                "model": resolved_model,
            }
    else:
        status_code = _minimax_status_code(data.get("base_resp"))
        if status_code not in (0, "0"):
            base_resp = data.get("base_resp") or {}
            status_msg = ""
            if isinstance(base_resp, dict):
                status_msg = str(base_resp.get("status_msg") or "")
            return {
                "success": False,
                "error": (
                    f"Image generation failed (status_code {status_code})"
                    + (f": {status_msg}" if status_msg else ".")
                ),
                "model": resolved_model,
                "status_code": status_code,
            }

        payload_data = data.get("data") or {}
        items = [
            {"b64_json": value} for value in payload_data.get("image_base64") or []
        ]
        items.extend({"url": value} for value in payload_data.get("image_urls") or [])

    images: list[dict[str, Any]] = []
    errors: list[str] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            errors.append(f"item {index}: invalid image record")
            continue
        error = item.get("error")
        if isinstance(error, dict):
            detail = error.get("message") or error.get("code") or error
            errors.append(f"item {index}: {detail}")
            continue
        if error:
            errors.append(f"item {index}: {error}")
            continue
        revised_prompt = item.get("revised_prompt") or ""
        if item.get("url"):
            images.append(
                {
                    "url": str(item["url"]),
                    "format": "url",
                    "mime_type": "",
                    "revised_prompt": revised_prompt,
                }
            )
        elif item.get("b64_json"):
            try:
                image_bytes = base64.b64decode(item["b64_json"], validate=True)
            except (binascii.Error, ValueError, TypeError) as exc:
                errors.append(f"item {index}: invalid base64 data: {exc}")
                continue
            extension, mime_type = _image_format(
                image_bytes, MINIMAX_DEFAULT_IMAGE_FORMAT
            )
            try:
                path = _write_unique_image(
                    _output_dir(output_dir or None),
                    _safe_image_stem(prompt),
                    index,
                    extension,
                    image_bytes,
                )
            except OSError as exc:
                errors.append(f"item {index}: could not save image: {exc}")
                continue
            images.append(
                {
                    "path": str(path),
                    "format": extension,
                    "mime_type": mime_type,
                    "revised_prompt": revised_prompt,
                }
            )
        else:
            errors.append(f"item {index}: missing image data")

    if not images:
        error_message = "The image API response did not include an image."
        if errors:
            error_message = "; ".join(errors)
        return {
            "success": False,
            "error": error_message,
            "model": resolved_model,
        }

    metadata = (
        {"success_count": len(images), "failed_count": len(errors)}
        if h3
        else data.get("metadata") or {}
    )
    return {
        "success": True,
        "prompt": prompt,
        "model": resolved_model,
        "requested_model": resolved_model,
        "response_format": payload["response_format"],
        **({"errors": errors} if errors else {}),
        "timeout": timeout,
        "images": images,
        "path": images[0].get("path", ""),
        "url": images[0].get("url", ""),
        "success_count": metadata.get("success_count"),
        "failed_count": metadata.get("failed_count"),
        "message": f"Generated {len(images)} image(s).",
    }


def image_generation_tools() -> list[Any]:
    """Return tools for generating standalone image files."""

    @geo_tool(
        category="image_generation",
        description=(
            "Generate an image from a text prompt. "
            "Use this when the user asks to create, draw, render, or generate "
            "a picture."
        ),
        available_in=("full", "fast"),
        # Decided when the tool list is built (per agent). If the key changes
        # afterwards, the ImportError fallback below still reports clearly.
        requires_packages=() if _minimax_image_enabled() else ("openai",),
    )
    def generate_image(
        prompt: str,
        size: str = DEFAULT_IMAGE_SIZE,
        quality: str = DEFAULT_IMAGE_QUALITY,
        model: str = "",
        output_dir: str = "",
        aspect_ratio: str = "",
        response_format: str = "",
        seed: int = 0,
        n: int = 1,
        prompt_optimizer: bool = False,
        subject_reference: str = "",
    ) -> dict[str, Any]:
        """Generate an image file from a text prompt.

        Args:
            prompt: Visual description of the image to generate.
            size: H3 accepts auto or WIDTHxHEIGHT (655360-20000000 pixels,
                aspect ratio from 1:3 to 3:1). For image-01 each dimension
                must be 512-2048 and divisible by 8. Other models accept
                1024x1024, 1024x1536, 1536x1024, or auto.
            quality: One of low, medium, high, or auto. Ignored by MiniMax.
            model: Image model to use, including MiniMax-H3-Image or
                MiniMax-H3-Image-Highspeed. H3 uses the regional API unless
                overridden by ``MINIMAX_H3_IMAGE_ENDPOINT``. Defaults to
                ``GEOAGENT_IMAGE_MODEL`` when set, otherwise the backend
                default. MiniMax is used only when no model is requested or
                the requested model is a MiniMax model, so an explicit
                OpenAI model still reaches OpenAI.
            output_dir: Optional directory for the generated image.
            aspect_ratio: MiniMax aspect ratio (for example ``1:1`` or
                ``16:9``). When set it takes priority over ``size``.
            response_format: MiniMax output format, ``url`` or ``base64``.
                H3 also accepts ``b64_json``.
            seed: Optional image-01 random seed.
            n: Number of MiniMax images to generate (1-10 for H3, 1-9 for
                image-01). With H3 base64 output, ``n`` times the image area
                must stay under the provider's batch pixel limit (80 million
                for JPEG), so large sizes need a smaller ``n`` or URL output.
            prompt_optimizer: Enable image-01 prompt optimization.
                H3 enables enhancement by default.
            subject_reference: Optional image-01 character reference image
                (URL or base64) to keep a consistent subject.

        Returns:
            A JSON-friendly result containing local image file paths and image
            metadata. The host UI can render the returned ``images`` list.
        """
        prompt = str(prompt or "").strip()
        if not prompt:
            return {"success": False, "error": "Image prompt is empty."}
        selected_model = (
            str(model or "").strip()
            or os.environ.get("GEOAGENT_IMAGE_MODEL", "").strip()
        )
        if selected_model in MINIMAX_H3_MODELS and not _minimax_image_enabled():
            return {
                "success": False,
                "error": "MINIMAX_API_KEY is required for H3 image generation.",
            }
        if _minimax_image_enabled() and (
            not selected_model or selected_model in MINIMAX_IMAGE_MODELS
        ):
            return _generate_minimax_image(
                prompt=prompt,
                size=size,
                model=model,
                output_dir=output_dir,
                aspect_ratio=aspect_ratio,
                response_format=response_format,
                seed=seed,
                n=n,
                prompt_optimizer=prompt_optimizer,
                subject_reference=subject_reference,
            )
        if not os.environ.get("OPENAI_API_KEY"):
            return {
                "success": False,
                "error": (
                    "OPENAI_API_KEY is required for image generation. Add an "
                    "OpenAI API key in OpenGeoAgent Settings > Model or set "
                    "OPENAI_API_KEY."
                ),
            }

        size = str(size or DEFAULT_IMAGE_SIZE).strip()
        if size not in SUPPORTED_IMAGE_SIZES:
            size = DEFAULT_IMAGE_SIZE
        quality = str(quality or DEFAULT_IMAGE_QUALITY).strip()
        if quality not in SUPPORTED_IMAGE_QUALITIES:
            quality = DEFAULT_IMAGE_QUALITY
        configured_model = os.environ.get("GEOAGENT_IMAGE_MODEL", "").strip()
        requested_model = str(model or configured_model or DEFAULT_IMAGE_MODEL).strip()
        requested_model = requested_model or DEFAULT_IMAGE_MODEL
        model = requested_model

        try:
            from openai import OpenAI
        except ImportError:
            return {
                "success": False,
                "error": "Install the openai extra to use the requested image model.",
            }

        timeout = _image_timeout()
        client = OpenAI(timeout=timeout)
        fallback_reason = ""
        try:
            response = _generate_openai_image(
                client,
                model=model,
                prompt=prompt,
                size=size,
                quality=quality,
            )
        except Exception as exc:
            if model != FALLBACK_IMAGE_MODEL and _is_image_model_permission_error(exc):
                fallback_reason = str(exc)
                model = FALLBACK_IMAGE_MODEL
                response = _generate_openai_image(
                    client,
                    model=model,
                    prompt=prompt,
                    size=size,
                    quality=quality,
                )
            else:
                return {
                    "success": False,
                    "error": (
                        f"Image generation failed with {model} "
                        f"within {timeout:g}s: {exc}"
                    ),
                    "model": model,
                    "timeout": timeout,
                }

        out_dir = _output_dir(output_dir or None)
        images: list[dict[str, Any]] = []
        decode_errors: list[str] = []
        for index, item in enumerate(_response_data_items(response), start=1):
            b64_json = _item_value(item, "b64_json")
            url = _item_value(item, "url")
            revised_prompt = _item_value(item, "revised_prompt")
            if b64_json:
                try:
                    image_bytes = base64.b64decode(str(b64_json), validate=True)
                except (binascii.Error, ValueError) as exc:
                    decode_errors.append(f"item {index}: {exc}")
                    continue
                stem = _safe_image_stem(prompt)
                suffix = time.strftime("%Y%m%d-%H%M%S")
                path = out_dir / f"{stem}-{suffix}-{index}.png"
                with open(path, "wb") as f:
                    f.write(image_bytes)
                images.append(
                    {
                        "path": str(path),
                        "format": "png",
                        "mime_type": "image/png",
                        "revised_prompt": revised_prompt or "",
                    }
                )
            elif url:
                images.append(
                    {
                        "url": str(url),
                        "format": "url",
                        "mime_type": "",
                        "revised_prompt": revised_prompt or "",
                    }
                )

        if not images:
            error_message = "The image API response did not include an image."
            if decode_errors:
                error_message = (
                    "The image API returned invalid base64 payload(s): "
                    + "; ".join(decode_errors)
                )
            return {
                "success": False,
                "error": error_message,
                "model": model,
            }

        return {
            "success": True,
            "prompt": prompt,
            "model": model,
            "requested_model": requested_model,
            "size": size,
            "quality": quality,
            "timeout": timeout,
            "images": images,
            "path": images[0].get("path", ""),
            "url": images[0].get("url", ""),
            "message": f"Generated {len(images)} image(s).",
            "fallback_reason": fallback_reason,
        }

    return [generate_image]


__all__ = ["image_generation_tools"]
