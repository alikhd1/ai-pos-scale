"""Write models-ai/dinov2_vits14.onnx from the official DINOv2-S checkpoint (needs torch and onnx)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main() -> None:
    import torch
    import dino_engine
    import onnx_engine
    out = os.path.join(ROOT, "models-ai", onnx_engine.MODEL_FILE)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    ex = dino_engine.DinoExtractor(os.path.join(ROOT, "models", dino_engine.WEIGHTS_FILE))
    size = dino_engine.INPUT_SIZE
    torch.onnx.export(ex.model, torch.zeros(1, 3, size, size), out, input_names=["x"], output_names=["y"],
                      opset_version=17, dynamo=False)
    print(out, round(os.path.getsize(out) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
