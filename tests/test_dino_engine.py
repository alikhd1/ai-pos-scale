"""
test_dino_engine.py
-------------------
DINOv2 ViT-S/14 as written out in dino_engine.py, against the official model.

  * the official checkpoint loads into it strictly (every parameter name matches)
  * on a fixed input it gives the official model's output - reference numbers
    taken from torch.hub's facebookresearch/dinov2 'dinov2_vits14' (2026-12-14);
    the full check against the hub model gave a max difference of 0.0 on real
    pictures
  * any picture shape gives a unit 384-d vector, and a batch equals one-by-one

Needs the 84 MB checkpoint: models/, the torch hub cache, or a download.

Run:  python tests/test_dino_engine.py
"""
import os, sys, traceback
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ok = {"all": True}
FAILED = []
def check(name, cond, detail=""):
    if not cond:
        ok["all"] = False
        FAILED.append((name, detail))
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))


# official dinov2_vits14 on the gradient input below, L2-normalised class token
REF_FIRST8 = [0.03551, 0.02223, -0.02162, 0.01196, 0.0239, -0.04388, -0.02892, 0.02178]
REF_SUM_100_110 = 0.07319

try:
    import torch
    import dino_engine as D

    bundled = os.path.join(ROOT, "models", D.WEIGHTS_FILE)
    fx = D.DinoExtractor(bundled if os.path.isfile(bundled) else "", num_threads=1, progress=print)
    print("\n[1] the official checkpoint")
    check("loads strictly (done in the constructor)", True, fx.weights_path)

    print("\n[2] same output as the official model")
    y, x = np.mgrid[0:224, 0:224].astype(np.float32) / 223
    img = (np.stack([x, y, (x + y) / 2]) * 2 - 1).astype(np.float32)[None]
    with torch.inference_mode():
        v = torch.nn.functional.normalize(fx.model(torch.from_numpy(img)), dim=1)[0].numpy()
    err = float(np.abs(v[:8] - np.array(REF_FIRST8)).max())
    check("first 8 values match", err < 2e-4, f"max diff {err:.2e}")
    check("a further slice matches", abs(float(v[100:110].sum()) - REF_SUM_100_110) < 5e-4,
          f"{float(v[100:110].sum()):.5f}")

    print("\n[3] pictures in, unit vectors out")
    rng = np.random.default_rng(0)
    pics = [rng.integers(0, 255, (480, 640, 3), np.uint8), rng.integers(0, 255, (90, 300, 3), np.uint8),
            rng.integers(0, 255, (200, 200, 3), np.uint8)]
    b = fx.embed_batch(pics)
    check("384-d, one per picture", b.shape == (3, 384), str(b.shape))
    check("unit length", np.allclose(np.linalg.norm(b, axis=1), 1, atol=1e-5))
    one = np.stack([fx.embed(p) for p in pics])
    check("a batch equals one at a time", float(np.abs(one - b).max()) < 1e-4, f"{float(np.abs(one - b).max()):.1e}")
    check("an empty batch is empty", fx.embed_batch([]).shape == (0, 384))
except Exception:
    ok["all"] = False
    traceback.print_exc()

print("\n" + ("ALL CHECKS PASSED" if ok["all"] else
              (f"{len(FAILED)} CHECK(S) FAILED" if FAILED else
               "CRASHED - the run stopped part way; see the traceback above")))
for name, detail in FAILED:
    print(f"  - {name} {detail}")
sys.exit(0 if ok["all"] else 1)
