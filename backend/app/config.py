"""Settings, read once from environment variables (see backend/.env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BACKEND_DIR.parent


@dataclass(frozen=True)
class Settings:
    # The trained model and its training outputs: <repo>/disease_classifier_v1
    # (model.onnx, class_names.json, preprocess.json, temperature.json, metrics.json).
    model_dir: Path = REPO_DIR / "disease_classifier_v1"
    onnx_file: str = "model.onnx"
    disease_info_path: Path = BACKEND_DIR / "app" / "data" / "disease_info.json"
    frontend_dist: Path = REPO_DIR / "frontend" / "dist"  # served by FastAPI if it exists

    max_upload_bytes: int = 8 * 1024 * 1024
    # Confidence bands on the top-1 probability: >= high -> "high",
    # >= low -> "medium", below -> "low" (which also means: ask an expert).
    # Tune with `python -m scripts.evaluate` on held-out images.
    high_confidence: float = 0.85
    low_confidence: float = 0.60
    top_k: int = 3

    cors_origins: tuple[str, ...] = ("*",)
    onnx_threads: int = 2

    @property
    def onnx_path(self) -> Path:
        return self.model_dir / self.onnx_file

    @property
    def preprocess_path(self) -> Path:
        return self.model_dir / "preprocess.json"

    @property
    def temperature_path(self) -> Path:
        return self.model_dir / "temperature.json"

    @property
    def class_names_path(self) -> Path:
        return self.model_dir / "class_names.json"

    @property
    def metrics_path(self) -> Path:
        return self.model_dir / "metrics.json"

    @property
    def model_version(self) -> str:
        return self.model_dir.name


def load_settings(env: dict[str, str] | None = None) -> Settings:
    e = os.environ if env is None else env
    d = Settings()

    def path(name: str, default: Path) -> Path:
        return Path(e[name]).expanduser() if e.get(name) else default

    origins = tuple(o.strip() for o in e.get("CORS_ORIGINS", "*").split(",") if o.strip()) or ("*",)
    s = Settings(
        model_dir=path("MODEL_DIR", d.model_dir),
        onnx_file=e.get("ONNX_FILE", d.onnx_file),
        disease_info_path=path("DISEASE_INFO_PATH", d.disease_info_path),
        frontend_dist=path("FRONTEND_DIST", d.frontend_dist),
        max_upload_bytes=int(e.get("MAX_UPLOAD_BYTES", d.max_upload_bytes)),
        high_confidence=float(e.get("HIGH_CONFIDENCE", d.high_confidence)),
        low_confidence=float(e.get("LOW_CONFIDENCE", d.low_confidence)),
        top_k=int(e.get("TOP_K", d.top_k)),
        cors_origins=origins,
        onnx_threads=int(e.get("ONNX_THREADS", d.onnx_threads)),
    )
    if not 0.0 < s.low_confidence < s.high_confidence <= 1.0:
        raise ValueError("Confidence thresholds must satisfy 0 < LOW_CONFIDENCE < HIGH_CONFIDENCE <= 1")
    if not 1 <= s.top_k <= 10:
        raise ValueError("TOP_K must be between 1 and 10")
    return s


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
