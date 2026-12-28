"""
onnx_engine.py
--------------
The same DINOv2-S network as dino_engine.py, run by ONNX Runtime.

Used by the add-on package for Adad (pastry_service.py), where PyTorch would
add 380 MB. On 150 real samples it gave the same vectors as PyTorch (cosine
1.00000) and the same answer every time; the 8-bit version of the network, a
quarter of the size, got 7 fewer right (100 against 107), so it is not used.

tools/export_onnx.py writes the model file from the official checkpoint.
"""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

import dino_engine

log = logging.getLogger("onnx")

MODEL_FILE = "dinov2_vits14.onnx"


class OnnxExtractor:
    """Normalised 384-d DINOv2 embeddings of BGR pictures, on the CPU."""

    backbone_id = dino_engine.BACKBONE_ID       # same vectors, so the same cache files
    dim = dino_engine.EMBEDDING_DIM

    def __init__(self, model: str, num_threads: int = 1):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(num_threads))
        opts.inter_op_num_threads = 1
        # a waiting thread must not burn the core Adad is drawing with
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"])
        self.embed(np.zeros((dino_engine.INPUT_SIZE, dino_engine.INPUT_SIZE, 3), np.uint8))   # warm-up
        log.info("DINOv2-S ready (%s, %d threads)", model, opts.intra_op_num_threads)

    def embed_batch(self, images: Sequence[np.ndarray]) -> np.ndarray:
        if len(images) == 0:
            return np.zeros((0, self.dim), np.float32)
        out = np.concatenate([self.session.run(None, {"x": dino_engine.DinoExtractor.preprocess(i)[None]})[0]
                              for i in images])
        return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)).astype(np.float32)

    def embed(self, image: np.ndarray) -> np.ndarray:
        return self.embed_batch([image])[0]
