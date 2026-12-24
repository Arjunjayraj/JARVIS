"""Safe HTTPS downloader and resolver for local Phase 2 wake-word models."""

from __future__ import annotations

import logging
import shutil
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from config.settings import PROJECT_ROOT

logger = logging.getLogger("jarvis.voice.models")

SHERPA_KWS_DIR_NAME = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
SHERPA_KWS_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
    f"{SHERPA_KWS_DIR_NAME}.tar.bz2"
)

OPENWAKEWORD_RELEASE_BASE = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1"
OPENWAKEWORD_FILES: dict[str, tuple[str, int]] = {
    "melspectrogram.onnx": (f"{OPENWAKEWORD_RELEASE_BASE}/melspectrogram.onnx", 100_000),
    "embedding_model.onnx": (f"{OPENWAKEWORD_RELEASE_BASE}/embedding_model.onnx", 500_000),
    "hey_jarvis_v0.1.onnx": (f"{OPENWAKEWORD_RELEASE_BASE}/hey_jarvis_v0.1.onnx", 100_000),
}

MIN_SHERPA_ARCHIVE_BYTES = 1_000_000
USER_AGENT = "JARVIS-Assistant/0.3"

WHISPER_TINY_DIR_NAME = "sherpa-onnx-whisper-tiny.en"
WHISPER_MODELS: dict[str, tuple[str, str]] = {
    "tiny.en": (
        WHISPER_TINY_DIR_NAME,
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
        "sherpa-onnx-whisper-tiny.en.tar.bz2",
    ),
    "base.en": (
        "sherpa-onnx-whisper-base.en",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
        "sherpa-onnx-whisper-base.en.tar.bz2",
    ),
    "base": (
        "sherpa-onnx-whisper-base",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
        "sherpa-onnx-whisper-base.tar.bz2",
    ),
}
WHISPER_TINY_URL = WHISPER_MODELS["tiny.en"][1]
MIN_WHISPER_ARCHIVE_BYTES = 10_000_000

PIPER_VOICE_DIR_NAME = "vits-piper-en_US-lessac-medium"
PIPER_VOICE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
    f"{PIPER_VOICE_DIR_NAME}.tar.bz2"
)
MIN_PIPER_ARCHIVE_BYTES = 10_000_000


@dataclass(frozen=True)
class SherpaModelFiles:
    """Resolved file paths inside the extracted sherpa-onnx KWS model directory."""

    model_dir: Path
    tokens: Path
    bpe_model: Path
    encoder: Path
    decoder: Path
    joiner: Path


@dataclass(frozen=True)
class OpenWakeWordModelFiles:
    """Resolved file paths for openWakeWord v0.5.1 ONNX models."""

    model_dir: Path
    melspectrogram: Path
    embedding: Path
    hey_jarvis: Path


@dataclass(frozen=True)
class WhisperModelFiles:
    """Resolved file paths inside the extracted sherpa-onnx Whisper model directory."""

    model_dir: Path
    encoder: Path
    decoder: Path
    tokens: Path


@dataclass(frozen=True)
class PiperTtsModelFiles:
    """Resolved file paths inside the extracted sherpa-onnx Piper VITS TTS directory."""

    model_dir: Path
    model: Path
    tokens: Path
    data_dir: Path


def _validate_https_url(url: str) -> None:
    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS model download URL: {url}")


def _download_file(
    url: str,
    dest_path: Path,
    *,
    min_bytes: int = 1024,
    timeout_sec: int = 120,
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    """Download a file atomically over HTTPS with minimum size validation."""
    _validate_https_url(url)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    msg = f"Downloading {dest_path.name} from {url}"
    logger.info(msg)
    if progress_cb:
        progress_cb(msg)

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status} while downloading {url}")
            with tmp_path.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 256)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    size = tmp_path.stat().st_size
    if size < min_bytes:
        tmp_path.unlink()
        raise RuntimeError(
            f"Downloaded file {dest_path.name} is unexpectedly small ({size} bytes < {min_bytes})"
        )

    tmp_path.replace(dest_path)
    done_msg = f"Downloaded {dest_path.name} ({size / (1024 * 1024):.2f} MiB)"
    logger.info(done_msg)
    if progress_cb:
        progress_cb(done_msg)
    return dest_path


def _safe_extract_tar_bz2(archive_path: Path, dest_dir: Path) -> None:
    """Extract a .tar.bz2 archive while blocking path traversal, absolute paths, and links."""
    dest_root = dest_dir.resolve()
    with tarfile.open(archive_path, mode="r:bz2") as tf:
        members = tf.getmembers()
        for member in members:
            if member.issym() or member.islnk():
                raise ValueError(f"Unsafe link entry in archive: {member.name}")
            member_path = (dest_root / member.name).resolve()
            try:
                member_path.relative_to(dest_root)
            except ValueError as exc:
                raise ValueError(
                    f"Archive entry escapes target directory: {member.name}"
                ) from exc
        tf.extractall(path=dest_root, members=members)


def _pick_onnx(model_dir: Path, prefix: str) -> Path:
    """Prefer int8-quantized ONNX model for lower RAM/CPU on Intel Core i3."""
    int8_matches = sorted(model_dir.glob(f"{prefix}*.int8.onnx"))
    if int8_matches:
        return int8_matches[0]
    all_matches = sorted(model_dir.glob(f"{prefix}*.onnx"))
    if all_matches:
        return all_matches[0]
    raise FileNotFoundError(f"No '{prefix}*.onnx' file found in {model_dir}")


def resolve_sherpa_model_files(models_dir: Path | None = None) -> SherpaModelFiles:
    root = models_dir if models_dir is not None else PROJECT_ROOT / "models"
    model_dir = root / SHERPA_KWS_DIR_NAME
    if not model_dir.is_dir():
        raise FileNotFoundError(f"sherpa-onnx KWS model directory missing: {model_dir}")

    tokens = model_dir / "tokens.txt"
    bpe_model = model_dir / "bpe.model"
    if not tokens.is_file():
        raise FileNotFoundError(f"Missing tokens.txt in {model_dir}")
    if not bpe_model.is_file():
        raise FileNotFoundError(f"Missing bpe.model in {model_dir}")

    return SherpaModelFiles(
        model_dir=model_dir,
        tokens=tokens,
        bpe_model=bpe_model,
        encoder=_pick_onnx(model_dir, "encoder"),
        decoder=_pick_onnx(model_dir, "decoder"),
        joiner=_pick_onnx(model_dir, "joiner"),
    )


def resolve_openwakeword_model_files(models_dir: Path | None = None) -> OpenWakeWordModelFiles:
    root = models_dir if models_dir is not None else PROJECT_ROOT / "models"
    model_dir = root / "openwakeword"
    mel = model_dir / "melspectrogram.onnx"
    emb = model_dir / "embedding_model.onnx"
    hj = model_dir / "hey_jarvis_v0.1.onnx"
    for path in (mel, emb, hj):
        if not path.is_file():
            raise FileNotFoundError(f"Missing openWakeWord model file: {path}")
    return OpenWakeWordModelFiles(
        model_dir=model_dir,
        melspectrogram=mel,
        embedding=emb,
        hey_jarvis=hj,
    )


def ensure_sherpa_kws_model(
    models_dir: Path | None = None,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> SherpaModelFiles:
    """Download and extract the English sherpa-onnx KWS model if not already present."""
    root = models_dir if models_dir is not None else PROJECT_ROOT / "models"
    root.mkdir(parents=True, exist_ok=True)
    model_dir = root / SHERPA_KWS_DIR_NAME
    if model_dir.is_dir():
        try:
            return resolve_sherpa_model_files(root)
        except FileNotFoundError:
            logger.warning("Incomplete sherpa-onnx directory found; re-downloading.")

    archive_path = root / f"{SHERPA_KWS_DIR_NAME}.tar.bz2"
    try:
        _download_file(
            SHERPA_KWS_URL,
            archive_path,
            min_bytes=MIN_SHERPA_ARCHIVE_BYTES,
            progress_cb=progress_cb,
        )
        msg = f"Extracting {archive_path.name} into {root}"
        logger.info(msg)
        if progress_cb:
            progress_cb(msg)
        _safe_extract_tar_bz2(archive_path, root)
    finally:
        if archive_path.exists():
            archive_path.unlink()

    return resolve_sherpa_model_files(root)


def ensure_openwakeword_models(
    models_dir: Path | None = None,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> OpenWakeWordModelFiles:
    """Download openWakeWord v0.5.1 ONNX models (for hey_jarvis benchmarking) if missing."""
    root = models_dir if models_dir is not None else PROJECT_ROOT / "models"
    oww_dir = root / "openwakeword"
    oww_dir.mkdir(parents=True, exist_ok=True)

    for filename, (url, min_bytes) in OPENWAKEWORD_FILES.items():
        dest = oww_dir / filename
        if dest.is_file() and dest.stat().st_size >= min_bytes:
            continue
        _download_file(url, dest, min_bytes=min_bytes, progress_cb=progress_cb)

    return resolve_openwakeword_model_files(root)


def _pick_onnx_contains(model_dir: Path, token: str, *, prefer_int8: bool = True) -> Path:
    """Pick an ONNX file containing token, preferring int8 or fp32 variants."""
    int8_matches = sorted(model_dir.glob(f"*{token}*.int8.onnx"))
    fp32_matches = sorted(
        p for p in model_dir.glob(f"*{token}*.onnx") if not p.name.endswith(".int8.onnx")
    )
    if prefer_int8:
        if int8_matches:
            return int8_matches[0]
        if fp32_matches:
            return fp32_matches[0]
    else:
        if fp32_matches:
            return fp32_matches[0]
        if int8_matches:
            return int8_matches[0]
    raise FileNotFoundError(f"No '*{token}*.onnx' file found in {model_dir}")


def _get_whisper_spec(model_name: str) -> tuple[str, str]:
    key = model_name.strip().lower()
    if key not in WHISPER_MODELS:
        supported = ", ".join(sorted(WHISPER_MODELS))
        raise ValueError(f"Unsupported Whisper model {model_name!r}. Supported: {supported}")
    return WHISPER_MODELS[key]


def resolve_whisper_model_files(
    models_dir: Path | None = None,
    *,
    model_name: str = "tiny.en",
    prefer_int8: bool = True,
) -> WhisperModelFiles:
    dir_name, _url = _get_whisper_spec(model_name)
    root = models_dir if models_dir is not None else PROJECT_ROOT / "models"
    model_dir = root / dir_name
    if not model_dir.is_dir():
        raise FileNotFoundError(f"sherpa-onnx Whisper model directory missing: {model_dir}")

    tokens_matches = sorted(model_dir.glob("*tokens.txt"))
    if not tokens_matches:
        raise FileNotFoundError(f"Missing *tokens.txt in {model_dir}")

    return WhisperModelFiles(
        model_dir=model_dir,
        encoder=_pick_onnx_contains(model_dir, "encoder", prefer_int8=prefer_int8),
        decoder=_pick_onnx_contains(model_dir, "decoder", prefer_int8=prefer_int8),
        tokens=tokens_matches[0],
    )


def resolve_piper_tts_model_files(models_dir: Path | None = None) -> PiperTtsModelFiles:
    root = models_dir if models_dir is not None else PROJECT_ROOT / "models"
    model_dir = root / PIPER_VOICE_DIR_NAME
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Piper TTS model directory missing: {model_dir}")

    preferred_model = model_dir / "en_US-lessac-medium.onnx"
    if preferred_model.is_file():
        model_path = preferred_model
    else:
        onnx_matches = sorted(model_dir.glob("*.onnx"))
        if not onnx_matches:
            raise FileNotFoundError(f"No '*.onnx' voice model found in {model_dir}")
        model_path = onnx_matches[0]

    tokens = model_dir / "tokens.txt"
    if not tokens.is_file():
        raise FileNotFoundError(f"Missing tokens.txt in {model_dir}")

    data_dir = model_dir / "espeak-ng-data"
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Missing espeak-ng-data directory in {model_dir}")

    return PiperTtsModelFiles(
        model_dir=model_dir,
        model=model_path,
        tokens=tokens,
        data_dir=data_dir,
    )


def ensure_whisper_stt_model(
    models_dir: Path | None = None,
    *,
    model_name: str = "tiny.en",
    progress_cb: Callable[[str], None] | None = None,
) -> WhisperModelFiles:
    """Download and extract a local sherpa-onnx Whisper STT model if missing."""
    dir_name, model_url = _get_whisper_spec(model_name)
    root = models_dir if models_dir is not None else PROJECT_ROOT / "models"
    root.mkdir(parents=True, exist_ok=True)
    model_dir = root / dir_name
    if model_dir.is_dir():
        try:
            return resolve_whisper_model_files(root, model_name=model_name)
        except FileNotFoundError:
            logger.warning("Incomplete Whisper STT directory found; re-downloading.")

    archive_path = root / f"{dir_name}.tar.bz2"
    try:
        _download_file(
            model_url,
            archive_path,
            min_bytes=MIN_WHISPER_ARCHIVE_BYTES,
            timeout_sec=300,
            progress_cb=progress_cb,
        )
        msg = f"Extracting {archive_path.name} into {root}"
        logger.info(msg)
        if progress_cb:
            progress_cb(msg)
        _safe_extract_tar_bz2(archive_path, root)
    finally:
        if archive_path.exists():
            archive_path.unlink()

    return resolve_whisper_model_files(root, model_name=model_name)


def ensure_piper_tts_model(
    models_dir: Path | None = None,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> PiperTtsModelFiles:
    """Download and extract the local Piper en_US-lessac-medium VITS TTS model if missing."""
    root = models_dir if models_dir is not None else PROJECT_ROOT / "models"
    root.mkdir(parents=True, exist_ok=True)
    model_dir = root / PIPER_VOICE_DIR_NAME
    if model_dir.is_dir():
        try:
            return resolve_piper_tts_model_files(root)
        except FileNotFoundError:
            logger.warning("Incomplete Piper TTS directory found; re-downloading.")

    archive_path = root / f"{PIPER_VOICE_DIR_NAME}.tar.bz2"
    try:
        _download_file(
            PIPER_VOICE_URL,
            archive_path,
            min_bytes=MIN_PIPER_ARCHIVE_BYTES,
            timeout_sec=300,
            progress_cb=progress_cb,
        )
        msg = f"Extracting {archive_path.name} into {root}"
        logger.info(msg)
        if progress_cb:
            progress_cb(msg)
        _safe_extract_tar_bz2(archive_path, root)
    finally:
        if archive_path.exists():
            archive_path.unlink()

    return resolve_piper_tts_model_files(root)


def ensure_all_wakeword_models(
    models_dir: Path | None = None,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[SherpaModelFiles, OpenWakeWordModelFiles]:
    """Ensure both sherpa-onnx universal KWS and openWakeWord comparison models exist."""
    sherpa_files = ensure_sherpa_kws_model(models_dir, progress_cb=progress_cb)
    oww_files = ensure_openwakeword_models(models_dir, progress_cb=progress_cb)
    return sherpa_files, oww_files


def ensure_all_voice_models(
    models_dir: Path | None = None,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[SherpaModelFiles, OpenWakeWordModelFiles, WhisperModelFiles, PiperTtsModelFiles]:
    """Ensure all local wake-word, Whisper STT, and Piper TTS models exist."""
    sherpa_files, oww_files = ensure_all_wakeword_models(models_dir, progress_cb=progress_cb)
    whisper_files = ensure_whisper_stt_model(models_dir, progress_cb=progress_cb)
    piper_files = ensure_piper_tts_model(models_dir, progress_cb=progress_cb)
    return sherpa_files, oww_files, whisper_files, piper_files


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    s_files, o_files, w_files, p_files = ensure_all_voice_models(progress_cb=print)
    print(f"sherpa-onnx encoder : {s_files.encoder.name}")
    print(f"sherpa-onnx decoder : {s_files.decoder.name}")
    print(f"sherpa-onnx joiner  : {s_files.joiner.name}")
    print(f"openWakeWord dir    : {o_files.model_dir}")
    print(f"Whisper encoder     : {w_files.encoder.name}")
    print(f"Whisper decoder     : {w_files.decoder.name}")
    print(f"Piper TTS model     : {p_files.model.name}")
