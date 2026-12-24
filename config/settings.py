"""Configuration and resource-limit settings for JARVIS."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed, secret-safe application settings loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime & resource optimization
    env: Literal["development", "production", "test"] = Field(
        default="development",
        validation_alias=AliasChoices("JARVIS_ENV", "env"),
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        validation_alias=AliasChoices("JARVIS_LOG_LEVEL", "log_level"),
    )
    cpu_threads: int = Field(
        default=2,
        ge=1,
        le=4,
        validation_alias=AliasChoices("JARVIS_CPU_THREADS", "cpu_threads"),
    )
    max_ram_mb: int = Field(
        default=1500,
        ge=256,
        le=6144,
        validation_alias=AliasChoices("JARVIS_MAX_RAM_MB", "max_ram_mb"),
    )

    # Voice & universal wake word
    wake_word: str = Field(
        default="jarvis",
        validation_alias=AliasChoices("JARVIS_WAKE_WORD", "wake_word"),
    )
    wake_word_engine: Literal["sherpa", "openwakeword", "hybrid"] = Field(
        default="sherpa",
        validation_alias=AliasChoices("JARVIS_WAKE_WORD_ENGINE", "wake_word_engine"),
    )
    wake_word_threshold: float = Field(
        default=0.25,
        ge=0.05,
        le=0.95,
        validation_alias=AliasChoices("JARVIS_WAKE_WORD_THRESHOLD", "wake_word_threshold"),
    )
    wake_word_boost: float = Field(
        default=1.5,
        ge=0.0,
        le=5.0,
        validation_alias=AliasChoices("JARVIS_WAKE_WORD_BOOST", "wake_word_boost"),
    )
    openwakeword_threshold: float = Field(
        default=0.40,
        ge=0.05,
        le=0.95,
        validation_alias=AliasChoices(
            "JARVIS_OPENWAKEWORD_THRESHOLD", "openwakeword_threshold"
        ),
    )
    vad_silence_sec: float = Field(
        default=0.75,
        ge=0.3,
        le=5.0,
        validation_alias=AliasChoices("JARVIS_VAD_SILENCE_SEC", "vad_silence_sec"),
    )
    wake_command_wait_sec: float = Field(
        default=1.5,
        ge=0.4,
        le=10.0,
        validation_alias=AliasChoices("JARVIS_WAKE_COMMAND_WAIT_SEC", "wake_command_wait_sec"),
    )
    vad_min_rms: float = Field(
        default=0.0045,
        ge=0.0005,
        le=0.2,
        validation_alias=AliasChoices("JARVIS_VAD_MIN_RMS", "vad_min_rms"),
    )
    pre_roll_sec: float = Field(
        default=1.5,
        ge=0.5,
        le=5.0,
        validation_alias=AliasChoices("JARVIS_PRE_ROLL_SEC", "pre_roll_sec"),
    )
    self_mute_cooldown_sec: float = Field(
        default=0.4,
        ge=0.0,
        le=3.0,
        validation_alias=AliasChoices(
            "JARVIS_SELF_MUTE_COOLDOWN_SEC", "self_mute_cooldown_sec"
        ),
    )
    listen_timeout_sec: int = Field(
        default=8,
        ge=2,
        le=60,
        validation_alias=AliasChoices("JARVIS_LISTEN_TIMEOUT_SEC", "listen_timeout_sec"),
    )
    followup_window_sec: int = Field(
        default=10,
        ge=0,
        le=120,
        validation_alias=AliasChoices("JARVIS_FOLLOWUP_WINDOW_SEC", "followup_window_sec"),
    )
    idle_unload_sec: int = Field(
        default=180,
        ge=0,
        le=3600,
        validation_alias=AliasChoices("JARVIS_IDLE_UNLOAD_SEC", "idle_unload_sec"),
    )
    wake_chime_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("JARVIS_WAKE_CHIME_ENABLED", "wake_chime_enabled"),
    )
    hud_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("JARVIS_HUD_ENABLED", "hud_enabled"),
    )
    stt_engine: str = Field(
        default="sherpa-whisper",
        validation_alias=AliasChoices("JARVIS_STT_ENGINE", "stt_engine"),
    )
    stt_model: str = Field(
        default="tiny.en",
        validation_alias=AliasChoices("JARVIS_STT_MODEL", "stt_model"),
    )
    stt_cloud_fallback: bool = Field(
        default=False,
        validation_alias=AliasChoices("JARVIS_STT_CLOUD_FALLBACK", "stt_cloud_fallback"),
    )
    tts_engine: str = Field(
        default="piper",
        validation_alias=AliasChoices("JARVIS_TTS_ENGINE", "tts_engine"),
    )
    tts_voice: str = Field(
        default="en_US-lessac-medium",
        validation_alias=AliasChoices("JARVIS_TTS_VOICE", "tts_voice"),
    )
    tts_speed: float = Field(
        default=1.0,
        ge=0.5,
        le=2.0,
        validation_alias=AliasChoices("JARVIS_TTS_SPEED", "tts_speed"),
    )
    voice_mode: Literal["live", "classic"] = Field(
        default="live",
        validation_alias=AliasChoices("JARVIS_VOICE_MODE", "voice_mode"),
    )
    live_model: str = Field(
        default="gemini-3.8-live",
        validation_alias=AliasChoices("JARVIS_LIVE_MODEL", "live_model"),
    )
    live_voice: str = Field(
        default="Charon",
        validation_alias=AliasChoices("JARVIS_LIVE_VOICE", "live_voice"),
    )
    live_language_mode: str = Field(
        default="auto",
        validation_alias=AliasChoices("JARVIS_LIVE_LANGUAGE_MODE", "live_language_mode"),
    )
    live_idle_timeout_sec: int = Field(
        default=15,
        ge=5,
        le=120,
        validation_alias=AliasChoices("JARVIS_LIVE_IDLE_TIMEOUT_SEC", "live_idle_timeout_sec"),
    )

    # AI Brain
    ai_provider: Literal["gemini", "openai", "anthropic", "ollama"] = Field(
        default="gemini",
        validation_alias=AliasChoices("JARVIS_AI_PROVIDER", "ai_provider"),
    )
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "gemini_api_key"),
    )
    gemini_model: str = Field(
        default="gemini-2.5-flash",
        validation_alias=AliasChoices("GEMINI_MODEL", "gemini_model"),
    )
    openai_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY", "openai_api_key"),
    )
    anthropic_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ANTHROPIC_API_KEY", "anthropic_api_key"),
    )
    ollama_base_url: str = Field(
        default="http://127.0.0.1:11434",
        validation_alias=AliasChoices("OLLAMA_BASE_URL", "ollama_base_url"),
    )
    ollama_model: str = Field(
        default="",
        validation_alias=AliasChoices("OLLAMA_MODEL", "ollama_model"),
    )
    ai_max_history_turns: int = Field(
        default=10,
        ge=0,
        le=50,
        validation_alias=AliasChoices("JARVIS_AI_MAX_HISTORY_TURNS", "ai_max_history_turns"),
    )
    ai_timeout_sec: int = Field(
        default=20,
        ge=3,
        le=120,
        validation_alias=AliasChoices("JARVIS_AI_TIMEOUT_SEC", "ai_timeout_sec"),
    )
    allow_cloud_sensitive_data: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "JARVIS_ALLOW_CLOUD_SENSITIVE_DATA", "allow_cloud_sensitive_data"
        ),
    )
    web_search_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("JARVIS_WEB_SEARCH_ENABLED", "web_search_enabled"),
    )

    # Memory
    db_path: str = Field(
        default="data/jarvis.db",
        validation_alias=AliasChoices("JARVIS_DB_PATH", "db_path"),
    )

    # macOS Automation
    allowed_folders: str = Field(
        default="~/Documents,~/Desktop",
        validation_alias=AliasChoices("JARVIS_ALLOWED_FOLDERS", "allowed_folders"),
    )
    approved_apps: str = Field(
        default="Visual Studio Code,Safari,Firefox,Notes,Reminders,Calculator,Calendar",
        validation_alias=AliasChoices("JARVIS_APPROVED_APPS", "approved_apps"),
    )

    # Secure Android Bridge (Private VPN + TLS)
    android_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("JARVIS_ANDROID_ENABLED", "android_enabled"),
    )
    android_host: str = Field(
        default="127.0.0.1",
        validation_alias=AliasChoices("JARVIS_ANDROID_HOST", "android_host"),
    )
    android_port: int = Field(
        default=8443,
        ge=1024,
        le=65535,
        validation_alias=AliasChoices("JARVIS_ANDROID_PORT", "android_port"),
    )
    tls_cert_path: str = Field(
        default="data/server.crt",
        validation_alias=AliasChoices("JARVIS_TLS_CERT_PATH", "tls_cert_path"),
    )
    tls_key_path: str = Field(
        default="data/server.key",
        validation_alias=AliasChoices("JARVIS_TLS_KEY_PATH", "tls_key_path"),
    )
    pairing_ttl_sec: int = Field(
        default=300,
        ge=30,
        le=3600,
        validation_alias=AliasChoices("JARVIS_PAIRING_TTL_SEC", "pairing_ttl_sec"),
    )
    session_ttl_sec: int = Field(
        default=86400,
        ge=300,
        le=604800,
        validation_alias=AliasChoices("JARVIS_SESSION_TTL_SEC", "session_ttl_sec"),
    )
    rate_limit_per_min: int = Field(
        default=30,
        ge=1,
        le=300,
        validation_alias=AliasChoices("JARVIS_RATE_LIMIT_PER_MIN", "rate_limit_per_min"),
    )

    @field_validator("gemini_api_key", "openai_api_key", "anthropic_api_key", mode="before")
    @classmethod
    def _empty_string_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("wake_word", mode="before")
    @classmethod
    def _normalize_wake_word(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @property
    def logs_dir(self) -> Path:
        return PROJECT_ROOT / "logs"

    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / "data"

    @property
    def models_dir(self) -> Path:
        return PROJECT_ROOT / "models"

    def resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path).expanduser()
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path

    def parsed_allowed_folders(self) -> list[Path]:
        return [
            Path(item.strip()).expanduser()
            for item in self.allowed_folders.split(",")
            if item.strip()
        ]

    def parsed_approved_apps(self) -> list[str]:
        return [item.strip() for item in self.approved_apps.split(",") if item.strip()]

    def apply_resource_limits(self) -> None:
        """Cap BLAS/OpenMP thread pools for low-power dual-core CPU operation."""
        threads = str(self.cpu_threads)
        os.environ["OMP_NUM_THREADS"] = threads
        os.environ["OPENBLAS_NUM_THREADS"] = threads
        os.environ["MKL_NUM_THREADS"] = threads
        os.environ["NUMEXPR_NUM_THREADS"] = threads

    def ensure_runtime_dirs(self, base_dir: Path | None = None) -> tuple[Path, Path]:
        """Ensure logs/ and data/ directories exist with owner-only 0700 permissions."""
        root = base_dir if base_dir is not None else PROJECT_ROOT
        logs_dir = root / "logs"
        data_dir = root / "data"
        for directory in (logs_dir, data_dir):
            directory.mkdir(parents=True, exist_ok=True)
            os.chmod(directory, 0o700)
        return logs_dir, data_dir

    def configured_secrets(self) -> list[str]:
        """Return non-empty raw secret values strictly for log redaction."""
        secrets: list[str] = []
        for candidate in (self.gemini_api_key, self.openai_api_key, self.anthropic_api_key):
            if candidate is not None:
                raw = candidate.get_secret_value().strip()
                if raw:
                    secrets.append(raw)
        return secrets

    def safe_summary(self) -> dict[str, object]:
        """Return a sanitized dictionary safe for display or audit logging."""
        return {
            "env": self.env,
            "log_level": self.log_level,
            "cpu_threads": self.cpu_threads,
            "max_ram_mb": self.max_ram_mb,
            "wake_word": self.wake_word,
            "wake_word_engine": self.wake_word_engine,
            "wake_word_threshold": self.wake_word_threshold,
            "vad_silence_sec": self.vad_silence_sec,
            "wake_command_wait_sec": self.wake_command_wait_sec,
            "vad_min_rms": self.vad_min_rms,
            "wake_chime_enabled": self.wake_chime_enabled,
            "hud_enabled": self.hud_enabled,
            "idle_unload_sec": self.idle_unload_sec,
            "stt_engine": self.stt_engine,
            "stt_model": self.stt_model,
            "stt_cloud_fallback": self.stt_cloud_fallback,
            "tts_engine": self.tts_engine,
            "tts_voice": self.tts_voice,
            "voice_mode": self.voice_mode,
            "live_model": self.live_model,
            "live_voice": self.live_voice,
            "live_language_mode": self.live_language_mode,
            "live_idle_timeout_sec": self.live_idle_timeout_sec,
            "ai_provider": self.ai_provider,
            "ai_max_history_turns": self.ai_max_history_turns,
            "gemini_model": self.gemini_model,
            "gemini_api_key_configured": self.gemini_api_key is not None,
            "openai_api_key_configured": self.openai_api_key is not None,
            "anthropic_api_key_configured": self.anthropic_api_key is not None,
            "allow_cloud_sensitive_data": self.allow_cloud_sensitive_data,
            "db_path": self.db_path,
            "android_enabled": self.android_enabled,
            "android_host": self.android_host,
            "android_port": self.android_port,
        }


def get_settings() -> Settings:
    """Load JARVIS settings from environment and optional .env file."""
    return Settings()
