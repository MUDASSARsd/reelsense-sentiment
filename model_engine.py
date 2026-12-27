"""Lightweight inference engine for Keras `.keras` BiLSTM sentiment models.

Supports two execution backends:
1. `numpy`: Extracts weights directly from `model.weights.h5` inside the
   Keras 3 `.keras` archive (no TensorFlow install required — fits comfortably
   inside Render's 512 MB free-tier RAM with sub-second cold starts).
2. `tensorflow`: Optional fallback when TensorFlow is installed and `USE_TF=1`
   is set, or when the model architecture is not the standard
   Embedding -> Bidirectional(LSTM) -> Dense(sigmoid) stack.
"""

from __future__ import annotations

import json
import os
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


@dataclass
class EngineStatus:
    loaded: bool
    engine: str | None
    model_path: str
    model_exists: bool
    error: str | None = None
    architecture: dict[str, Any] | None = None


class NumpyBiLSTMModel:
    """Exact NumPy forward pass for Embedding -> Bidirectional(LSTM) -> Dense(sigmoid)."""

    def __init__(
        self,
        embedding_weights: np.ndarray,
        fwd_kernel: np.ndarray,
        fwd_recurrent_kernel: np.ndarray,
        fwd_bias: np.ndarray,
        bwd_kernel: np.ndarray,
        bwd_recurrent_kernel: np.ndarray,
        bwd_bias: np.ndarray,
        dense_kernel: np.ndarray,
        dense_bias: np.ndarray,
        merge_mode: str = "concat",
        activation: str = "sigmoid",
        mask_zero: bool = False,
        architecture: dict[str, Any] | None = None,
    ) -> None:
        self.embedding = embedding_weights.astype(np.float32)
        self.fwd = (
            fwd_kernel.astype(np.float32),
            fwd_recurrent_kernel.astype(np.float32),
            fwd_bias.astype(np.float32),
        )
        self.bwd = (
            bwd_kernel.astype(np.float32),
            bwd_recurrent_kernel.astype(np.float32),
            bwd_bias.astype(np.float32),
        )
        self.dense_kernel = dense_kernel.astype(np.float32)
        self.dense_bias = dense_bias.astype(np.float32)
        self.merge_mode = merge_mode
        self.activation = activation
        self.mask_zero = mask_zero
        self.architecture = architecture or {}

    @staticmethod
    def _run_lstm(
        x: np.ndarray,
        kernel: np.ndarray,
        recurrent_kernel: np.ndarray,
        bias: np.ndarray,
        reverse: bool = False,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Vectorized batch LSTM matching Keras gate ordering [i, f, c, o] and optional masking."""
        batch_size, seq_len, _ = x.shape
        units = recurrent_kernel.shape[0]

        h = np.zeros((batch_size, units), dtype=np.float32)
        c = np.zeros((batch_size, units), dtype=np.float32)

        # Precompute input projection across all timesteps in one BLAS call
        x_proj = x @ kernel + bias  # (batch, seq_len, 4 * units)

        steps = range(seq_len - 1, -1, -1) if reverse else range(seq_len)
        for t in steps:
            gates = x_proj[:, t, :] + h @ recurrent_kernel
            i = _sigmoid(gates[:, :units])
            f = _sigmoid(gates[:, units : 2 * units])
            g = np.tanh(gates[:, 2 * units : 3 * units])
            o = _sigmoid(gates[:, 3 * units :])
            new_c = f * c + i * g
            new_h = o * np.tanh(new_c)
            if mask is not None:
                m = mask[:, t : t + 1]
                c = np.where(m, new_c, c)
                h = np.where(m, new_h, h)
            else:
                c = new_c
                h = new_h

        return h

    def predict(self, sequences: np.ndarray) -> np.ndarray:
        seqs = np.asarray(sequences, dtype=np.int32)
        if seqs.ndim == 1:
            seqs = seqs[None, :]

        vocab_size = self.embedding.shape[0]
        seqs = np.clip(seqs, 0, vocab_size - 1)
        mask = (seqs != 0) if self.mask_zero else None

        emb = self.embedding[seqs]  # (batch, seq_len, emb_dim)
        h_fwd = self._run_lstm(emb, *self.fwd, reverse=False, mask=mask)
        h_bwd = self._run_lstm(emb, *self.bwd, reverse=True, mask=mask)

        if self.merge_mode == "concat":
            h = np.concatenate([h_fwd, h_bwd], axis=-1)
        elif self.merge_mode == "sum":
            h = h_fwd + h_bwd
        elif self.merge_mode == "ave":
            h = 0.5 * (h_fwd + h_bwd)
        elif self.merge_mode == "mul":
            h = h_fwd * h_bwd
        else:
            raise ValueError(f"Unsupported Bidirectional merge_mode: {self.merge_mode}")

        logits = h @ self.dense_kernel + self.dense_bias
        if self.activation == "sigmoid":
            return _sigmoid(logits).ravel()
        return logits.ravel()

    @classmethod
    def from_keras_archive(cls, keras_path: Path) -> "NumpyBiLSTMModel":
        try:
            import h5py
        except ImportError as exc:
            raise RuntimeError("h5py is required to load .keras weights with NumPy engine") from exc

        if not zipfile.is_zipfile(keras_path):
            raise ValueError(f"{keras_path.name} is not a valid Keras 3 .keras ZIP archive")

        with zipfile.ZipFile(keras_path, "r") as zf:
            names = set(zf.namelist())
            if "config.json" not in names or "model.weights.h5" not in names:
                raise ValueError(
                    f"{keras_path.name} is missing config.json or model.weights.h5 "
                    f"(found: {sorted(names)})"
                )
            config = json.loads(zf.read("config.json").decode("utf-8"))
            weights_bytes = zf.read("model.weights.h5")

        # Validate expected Sequential layers (SpatialDropout1D/Dropout are identity at inference)
        layers = config.get("config", {}).get("layers", [])
        input_max_len: int | None = None
        for layer in layers:
            if layer.get("class_name") == "InputLayer":
                bshape = layer.get("config", {}).get("batch_shape") or layer.get("config", {}).get(
                    "batch_input_shape"
                )
                if isinstance(bshape, list) and len(bshape) >= 2 and isinstance(bshape[1], int):
                    input_max_len = bshape[1]
                break

        meaningful_layers = [
            layer
            for layer in layers
            if layer.get("class_name") not in ("InputLayer", "Dropout", "SpatialDropout1D")
        ]
        class_names = [layer.get("class_name") for layer in meaningful_layers]
        if class_names != ["Embedding", "Bidirectional", "Dense"]:
            raise ValueError(
                f"NumPy engine expects [Embedding, Bidirectional, Dense], got {class_names}"
            )

        emb_cfg = meaningful_layers[0].get("config", {})
        mask_zero = bool(emb_cfg.get("mask_zero", False))

        bi_cfg = meaningful_layers[1].get("config", {})
        merge_mode = bi_cfg.get("merge_mode", "concat")
        inner_cfg = bi_cfg.get("layer", {}).get("config", {})
        if bi_cfg.get("layer", {}).get("class_name") != "LSTM":
            raise ValueError("Bidirectional inner layer must be LSTM for NumPy engine")
        if inner_cfg.get("return_sequences", False):
            raise ValueError("NumPy engine currently supports return_sequences=False only")

        dense_cfg = meaningful_layers[2].get("config", {})
        dense_activation = dense_cfg.get("activation", "sigmoid")

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
            tmp.write(weights_bytes)
            tmp_path = Path(tmp.name)

        try:
            with h5py.File(tmp_path, "r") as h5:
                arrays = _collect_keras3_h5_arrays(h5)
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

        emb_w = _find_embedding_weight(arrays)
        fwd_k, fwd_rk, fwd_b, bwd_k, bwd_rk, bwd_b = _find_bidirectional_lstm_weights(arrays)
        dense_k, dense_b = _find_dense_weights(arrays)

        architecture = {
            "vocab_size": int(emb_w.shape[0]),
            "embedding_dim": int(emb_w.shape[1]),
            "lstm_units": int(fwd_rk.shape[0]),
            "merge_mode": merge_mode,
            "mask_zero": mask_zero,
            "max_len": input_max_len,
            "dense_units": int(dense_k.shape[1]),
            "dense_activation": dense_activation,
            "total_params": int(
                emb_w.size
                + fwd_k.size
                + fwd_rk.size
                + fwd_b.size
                + bwd_k.size
                + bwd_rk.size
                + bwd_b.size
                + dense_k.size
                + dense_b.size
            ),
        }

        return cls(
            embedding_weights=emb_w,
            fwd_kernel=fwd_k,
            fwd_recurrent_kernel=fwd_rk,
            fwd_bias=fwd_b,
            bwd_kernel=bwd_k,
            bwd_recurrent_kernel=bwd_rk,
            bwd_bias=bwd_b,
            dense_kernel=dense_k,
            dense_bias=dense_b,
            merge_mode=merge_mode,
            activation=dense_activation,
            mask_zero=mask_zero,
            architecture=architecture,
        )


def _collect_keras3_h5_arrays(h5_file: Any) -> list[tuple[str, np.ndarray]]:
    """Collect all HDF5 dataset paths and numpy arrays preserving file order."""
    out: list[tuple[str, np.ndarray]] = []

    def visitor(name: str, obj: Any) -> None:
        if hasattr(obj, "shape"):
            out.append((name.lower(), np.array(obj)))

    h5_file.visititems(visitor)
    return out


def _find_embedding_weight(arrays: list[tuple[str, np.ndarray]]) -> np.ndarray:
    for name, arr in arrays:
        if "embedding" in name and arr.ndim == 2:
            return arr
    raise ValueError("Could not locate Embedding weight matrix in model.weights.h5")


def _extract_lstm_triplet(items: list[tuple[str, np.ndarray]], label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(items) < 3:
        raise ValueError(f"Expected 3 LSTM tensors for {label}, found {len(items)}")

    kernel = None
    recurrent_kernel = None
    bias = None
    two_d: list[tuple[str, np.ndarray]] = []
    for name, arr in items:
        if arr.ndim == 1:
            bias = arr
        elif arr.ndim == 2:
            two_d.append((name, arr))
            if name.endswith("recurrent_kernel"):
                recurrent_kernel = arr
            elif name.endswith("kernel"):
                kernel = arr

    if (kernel is None or recurrent_kernel is None) and len(two_d) >= 2:
        # Check unambiguous shape match first (for our model: kernel=(128,256), recurrent=(64,256))
        square_ish = [pair for pair in two_d if pair[1].shape[0] * 4 == pair[1].shape[1]]
        non_square = [pair for pair in two_d if pair[1].shape[0] * 4 != pair[1].shape[1]]
        if len(square_ish) == 1 and len(non_square) == 1:
            recurrent_kernel = square_ish[0][1]
            kernel = non_square[0][1]
        else:
            # Keras 3 stores LSTM cell vars in order: vars/0=kernel, vars/1=recurrent_kernel, vars/2=bias
            sorted_2d = sorted(two_d, key=lambda pair: pair[0])
            kernel = sorted_2d[0][1]
            recurrent_kernel = sorted_2d[1][1]

    if bias is None or kernel is None or recurrent_kernel is None:
        raise ValueError(f"Could not resolve LSTM kernel/recurrent_kernel/bias for {label}")

    if bias.ndim != 1 or recurrent_kernel.shape[0] * 4 != recurrent_kernel.shape[1]:
        raise ValueError(
            f"Unexpected {label} LSTM tensor shapes: "
            f"kernel={kernel.shape}, recurrent={recurrent_kernel.shape}, bias={bias.shape}"
        )
    return kernel, recurrent_kernel, bias


def _find_bidirectional_lstm_weights(
    arrays: list[tuple[str, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fwd = [(n, a) for n, a in arrays if "bidirectional" in n and "forward" in n]
    bwd = [(n, a) for n, a in arrays if "bidirectional" in n and "backward" in n]

    if not fwd or not bwd:
        # Alternate Keras 3 layout: layers/bidirectional/vars/0..5
        bi_all = sorted(
            [(n, a) for n, a in arrays if "bidirectional" in n],
            key=lambda pair: pair[0],
        )
        if len(bi_all) >= 6:
            fwd = bi_all[:3]
            bwd = bi_all[3:6]

    fwd_k, fwd_rk, fwd_b = _extract_lstm_triplet(fwd, "forward")
    bwd_k, bwd_rk, bwd_b = _extract_lstm_triplet(bwd, "backward")
    return fwd_k, fwd_rk, fwd_b, bwd_k, bwd_rk, bwd_b


def _find_dense_weights(arrays: list[tuple[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    dense = sorted(
        [(n, a) for n, a in arrays if "dense" in n],
        key=lambda pair: pair[0],
    )
    if len(dense) < 2:
        raise ValueError(f"Expected Dense kernel and bias, found {len(dense)} tensors")
    kernel = next((a for _, a in dense if a.ndim == 2), None)
    bias = next((a for _, a in dense if a.ndim == 1), None)
    if kernel is None or bias is None:
        raise ValueError("Dense layer missing 2D kernel or 1D bias")
    return kernel, bias


class SentimentModelManager:
    """Downloads (optional MODEL_URL) and loads the Keras sentiment model."""

    def __init__(self, model_path: str | Path, model_url: str | None = None) -> None:
        self.model_path = Path(model_path)
        self.model_url = (model_url or "").strip() or None
        self._model: Any = None
        self._engine: str | None = None
        self._error: str | None = None
        self._architecture: dict[str, Any] | None = None

    def _maybe_download_model(self) -> None:
        if self.model_path.exists() or not self.model_url:
            return
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.model_path.with_suffix(self.model_path.suffix + ".download")
        req = urllib.request.Request(
            self.model_url,
            headers={"User-Agent": "imdb-sentiment-app/1.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out:
            out.write(resp.read())
        tmp_path.replace(self.model_path)

    def load(self) -> EngineStatus:
        try:
            self._maybe_download_model()
        except Exception as exc:
            self._error = f"Failed to download model from MODEL_URL: {exc}"
            return self.status()

        if not self.model_path.exists():
            self._model = None
            self._engine = None
            self._error = (
                f"Model file '{self.model_path.name}' not found. "
                "Export 'sentiment_lstm_model.keras' from Untitled8.ipynb and place it in the project root "
                "(or set MODEL_URL in Render environment variables)."
            )
            return self.status()

        prefer_tf = os.getenv("USE_TF", "0").strip().lower() in ("1", "true", "yes")
        numpy_err: str | None = None

        if not prefer_tf:
            try:
                model = NumpyBiLSTMModel.from_keras_archive(self.model_path)
                self._model = model
                self._engine = "numpy"
                self._architecture = model.architecture
                self._error = None
                return self.status()
            except Exception as exc:
                numpy_err = str(exc)

        try:
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
            from tensorflow.keras.models import load_model

            tf_model = load_model(str(self.model_path))
            self._model = tf_model
            self._engine = "tensorflow"
            self._architecture = {
                "total_params": int(tf_model.count_params()),
                "input_shape": [int(x) if x is not None else None for x in tf_model.input_shape],
            }
            self._error = None
            return self.status()
        except Exception as tf_exc:
            if numpy_err:
                self._error = f"NumPy loader failed ({numpy_err}); TensorFlow fallback failed ({tf_exc})"
            else:
                self._error = f"TensorFlow loader failed ({tf_exc})"
            self._model = None
            self._engine = None
            return self.status()

    def predict(self, sequences: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError(self._error or "Sentiment model is not loaded.")
        seqs = np.asarray(sequences, dtype=np.int32)
        if seqs.ndim == 1:
            seqs = seqs[None, :]
        if self._engine == "tensorflow":
            return self._model.predict(seqs, verbose=0).ravel().astype(float)
        return self._model.predict(seqs).astype(float)

    def status(self) -> EngineStatus:
        return EngineStatus(
            loaded=self._model is not None,
            engine=self._engine,
            model_path=str(self.model_path),
            model_exists=self.model_path.exists(),
            error=self._error,
            architecture=self._architecture,
        )
