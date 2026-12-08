"""Leaf-disease classifier: runtime selection, inference and result shaping."""
from __future__ import annotations

import logging
import time
from typing import Callable

import numpy as np

from ..config import Settings
from .knowledge import Disease, load_knowledge, load_temperature
from .preprocess import ModelSpec, to_batch

log = logging.getLogger("krishimithra.classifier")

Backend = Callable[[np.ndarray], np.ndarray]  # model input batch -> (1, N) logits


class _OnnxBackend:
    runtime = "onnx"

    def __init__(self, path, spec: ModelSpec, threads: int):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        inputs = [i.name for i in self._sess.get_inputs()]
        outputs = [o.name for o in self._sess.get_outputs()]
        # Use the names from preprocess.json when the graph has them; otherwise the first input/output.
        self._input = spec.input_name if spec.input_name in inputs else inputs[0]
        self._output = spec.output_name if spec.output_name in outputs else outputs[0]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self._sess.run([self._output], {self._input: x})[0]


def calibrated_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """softmax(logits / T): T was fitted on the validation set so confidences match accuracy."""
    z = np.asarray(logits, dtype=np.float64).reshape(-1) / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


def confidence_level(conf: float, high: float, low: float) -> str:
    return "high" if conf >= high else "medium" if conf >= low else "low"


def build_result(probs: np.ndarray, class_ids: list[str], diseases: dict[str, Disease], settings: Settings) -> dict:
    """Turn class probabilities into the API response (see schemas.ScanResponse)."""
    order = np.argsort(probs)[::-1][: settings.top_k]
    predictions = [
        {
            "rank": rank,
            "label": class_ids[int(i)],
            "name": diseases[class_ids[int(i)]].name,
            "confidence": round(float(probs[i]), 4),
            "is_healthy": diseases[class_ids[int(i)]].healthy,
        }
        for rank, i in enumerate(order, start=1)
    ]
    top = predictions[0]
    disease = diseases[top["label"]]
    level = confidence_level(top["confidence"], settings.high_confidence, settings.low_confidence)
    needs_expert = level == "low"

    if needs_expert:
        message = "The scan is not certain. Retake a clearer photo, or show the plant to your local KVK or Krishi Bhavan."
    elif disease.healthy:
        message = "No disease found. This leaf looks healthy." if level == "high" else "This leaf may be healthy. Retake a clearer photo to be sure."
    elif level == "high":
        message = f"This leaf most likely has {disease.name}."
    else:
        message = f"This leaf may have {disease.name}. Retake a clearer photo to be sure."

    return {
        "success": True,
        "label": top["label"],
        "disease": disease.name,
        "is_healthy": disease.healthy,
        "confidence": top["confidence"],
        "confidence_level": level,
        "needs_expert": needs_expert,
        "message": message,
        # Low confidence: no autonomous advice, the farmer is sent to an expert instead.
        "advice": [] if needs_expert else list(disease.advice),
        "predictions": predictions,
    }


class Classifier:
    def __init__(
        self,
        backend: Backend,
        class_ids: list[str],
        diseases: dict[str, Disease],
        settings: Settings,
        spec: ModelSpec | None = None,
        temperature: float = 1.0,
        runtime: str = "custom",
    ):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self._backend = backend
        self.class_ids = class_ids
        self.diseases = diseases
        self.settings = settings
        self.spec = spec or ModelSpec()
        self.temperature = temperature
        self.runtime = runtime
        self._warmup()

    @classmethod
    def load(cls, settings: Settings) -> "Classifier":
        class_ids, diseases = load_knowledge(settings.class_names_path, settings.disease_info_path)
        if not settings.onnx_path.exists():
            raise FileNotFoundError(f"No model found at {settings.onnx_path}. Set MODEL_DIR / ONNX_FILE.")
        spec = ModelSpec.load(settings.preprocess_path) if settings.preprocess_path.exists() else ModelSpec()
        temperature = load_temperature(settings.temperature_path)
        backend = _OnnxBackend(settings.onnx_path, spec, settings.onnx_threads)
        log.info(
            "Loaded %s from %s: %d classes, input %s, temperature %.3f",
            backend.runtime, settings.onnx_path, len(class_ids), spec.input_shape, temperature,
        )
        return cls(backend, class_ids, diseases, settings, spec, temperature, backend.runtime)

    def _warmup(self) -> None:
        """The first call is slow (graph optimisation). Do it at start-up and check the output size."""
        out = np.asarray(self._backend(np.zeros(self.spec.input_shape, np.float32)))
        if out.shape[-1] != len(self.class_ids):
            raise ValueError(f"The model outputs {out.shape[-1]} classes but class_names.json lists {len(self.class_ids)}.")

    def probabilities(self, image_bytes: bytes) -> np.ndarray:
        x = to_batch(image_bytes, self.spec)
        return calibrated_softmax(self._backend(x), self.temperature)

    def predict(self, image_bytes: bytes) -> dict:
        t0 = time.perf_counter()
        result = build_result(self.probabilities(image_bytes), self.class_ids, self.diseases, self.settings)
        result["model_version"] = f"{self.settings.model_version} ({self.runtime})"
        result["inference_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return result
