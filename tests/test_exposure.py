"""
test_exposure.py
----------------
Fitting the camera's exposure to a shiny tray.

A simulated camera reproduces what the till's camera did over its polished
steel tray (95% of the tray clipped at -6, 35% at -7, 9% at -8, 3% at -9),
with a lamp reflection that stays white at every setting. The fit must:
  * pick the brightest exposure that leaves the tray un-clipped (-9)
  * look only inside the tray, not at the bright counter around it
  * come back up when the light got dimmer since the last fit
  * give up cleanly on a camera that ignores manual exposure

Run:  python tests/test_exposure.py
"""
import os, sys
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rtk_camera import fit_exposure, clipped_fraction
from tray_segment import tray_motion

ok = {"all": True}
def check(name, cond, detail=""):
    ok["all"] &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))


class ShinyTray:
    """Tray brightness doubles with each exposure step, like log2-seconds DirectShow values."""
    def __init__(self, light=1.0, honours=True):
        self.e, self.light, self.honours, self.calls = -6.0, light, honours, 0
        rng = np.random.default_rng(1)
        self.base = np.clip(rng.normal(14.0, 3.0, (240, 320)), 1, None)    # tray texture at e = -9 is ~112
    def set(self, e):
        self.calls += 1
        if not self.honours:
            return None
        self.e = e
        return e
    def grab(self):
        v = self.base * 8.0 * self.light * 2.0 ** (self.e + 9)
        img = np.repeat(np.clip(v, 0, 255)[..., None], 3, axis=2).astype(np.uint8)
        cv2.circle(img, (200, 80), 9, (255, 255, 255), -1)                 # a lamp reflection
        img[:, :30] = 255                                                   # the white counter beside it
        return img


mask = np.zeros((240, 320), np.uint8)
mask[10:230, 40:310] = 255

print("\n[1] the till's tray")
cam = ShinyTray()
e, notes = fit_exposure(cam.set, cam.grab, -6.0, mask)
for n in notes:
    print("      " + n)
check("the brightest un-clipped exposure is chosen", e is not None and -10 <= e <= -8, str(e))
cam.set(e)
check("at most 5% of the tray is clipped there", clipped_fraction(cam.grab(), mask) <= 0.05,
      f"{100 * clipped_fraction(cam.grab(), mask):.1f}%")
cam.set(e + 1)
check("and one step brighter would be clipped", clipped_fraction(cam.grab(), mask) > 0.05)
check("the counter outside the tray is ignored", clipped_fraction(cam.grab(), None) > clipped_fraction(cam.grab(), mask))

print("\n[2] the light got dimmer since the last fit")
dim = ShinyTray(light=0.25)
e2, _ = fit_exposure(dim.set, dim.grab, e, mask)
check("the exposure comes back up", e2 is not None and e2 > e, f"{e} -> {e2}")

print("\n[3] a camera that ignores it")
deaf = ShinyTray(honours=False)
e3, notes3 = fit_exposure(deaf.set, deaf.grab, -6.0, mask)
check("nothing is fitted, and it says why", e3 is None and "does not take" in notes3[-1])

print("\n[4] 'take your hands away' must mean a hand, not the lights")
rng = np.random.default_rng(5)
tray_img = np.clip(rng.normal(112, 20, (72, 128)), 0, 255).astype(np.uint8)
tmask = np.zeros((72, 128), np.uint8)
cv2.rectangle(tmask, (16, 10), (112, 62), 255, -1)
def noisy(img, gain=1.0):
    return np.clip(img.astype(np.float32) * gain + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
still = tray_motion(noisy(tray_img), noisy(tray_img), tmask)
check("a still tray is still", still < 0.01, f"{100 * still:.2f}%")
flick = tray_motion(noisy(tray_img), noisy(tray_img, 1.3), tmask)
check("30% flicker of the lights is still", flick < 0.01, f"{100 * flick:.2f}%")
old = float(np.abs(noisy(tray_img).astype(np.float32) - noisy(tray_img, 1.3).astype(np.float32)).mean())
check("(the old whole-picture average called that movement)", old > 2.5, f"mean diff {old:.1f} > 2.5")
outside = tray_img.copy(); outside[:, :12] = 0; outside[:8, :] = 255
check("someone moving beside the tray is ignored", tray_motion(noisy(tray_img), noisy(outside), tmask) < 0.01)
hand = tray_img.copy(); cv2.rectangle(hand, (16, 30), (45, 62), 200, -1)
hm = tray_motion(noisy(tray_img), noisy(hand), tmask)
check("a hand over the tray is movement", hm > 0.05, f"{100 * hm:.1f}%")
hm2 = tray_motion(noisy(tray_img), noisy(hand, 1.3), tmask)
check("even while the lights flicker", hm2 > 0.05, f"{100 * hm2:.1f}%")

print("\n" + ("ALL CHECKS PASSED" if ok["all"] else "SOME CHECKS FAILED"))
sys.exit(0 if ok["all"] else 1)
