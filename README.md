# AI POS Scale (ترازوی هوشمند فروشگاهی)

Desktop point-of-sale application for a pastry counter with a **scale + camera** terminal
(Realtek RTKCam based camera module, RS-232 or USB weighing indicator, ESC/POS thermal
printer). The cashier puts a pastry on the scale; the camera names it, the scale weighs
it, and it goes on the invoice.

There is **nothing to set up**: no tray outline, no empty-tray picture. Every confirmed
sale is kept as a labelled picture, and the model learns from those in the background. A
new pastry can also be introduced and shown to the camera on purpose (F7).

```
+----------------------------------------------+-------------------------------------+
|  Camera, with a box and a name on the        |  weight 0.568 kg   (scale status)   |
|  pastry that was just added: [بامیه 99%]      |  search + product list (by hand)    |
|                                               |  item | kg | price/kg | total | x   |
|  568 g - which pastry is it?                  |  Grand total                        |
|  [ بامیه 99% ]   (one button when sure,       |  Delete | Clear | Checkout & Print  |
|                   two or three when not)      |  Settings                           |
+----------------------------------------------+-------------------------------------+
```

## Modules

| file | role |
|------|------|
| `app.py` | PyQt6 GUI, the sale, settings dialog, `--selftest` |
| `collection.py` | turns weight readings and frames into before/after samples; product list; upload |
| `suggest.py` | names the new item: change crop, sample gallery, linear classifier retrained after each sale |
| `benchmark.py` | accuracy and speed in real use: `benchmark.csv`, and the figures in Settings |
| `dino_engine.py` | DINOv2 ViT-S/14 in pure PyTorch: the embeddings behind the suggestions |
| `rtk_camera.py` | ctypes binding of `RTKCamSDK.dll` (+ OpenCV fallback, camera thread) |
| `hid_scale.py` | USB HID scales (the kind that is not a COM port at all) |
| `diagnostics.py` | zip with the camera frame, settings, log and crash evidence, for support |
| `scale_driver.py` | serial scale reader/parser, simulator, live monitor, auto-detect diagnosis |
| `printer_driver.py` | ESC/POS builder, Windows-spooler / COM transports, Persian bitmap receipts |
| `settings_manager.py` | `config.json` load/save with defaults |
| `translations.py` | English / Persian UI strings |
| `tests/` | head-less regression suites (`python tests/run_all.py`) |
| `build.bat` | one-click PyInstaller build |

## Run from source

```bat
python -m pip install -r requirements.txt
python app.py                 (Persian UI by default; --lang en for English)
python app.py --selftest      (head-less diagnostics -> selftest_report.txt)
python tests/run_all.py       (regression tests, no hardware needed)
```

Updating a till that runs from source is `git pull` then `python -m pip install -r
requirements.txt` - the second step matters, because a missing `certifi` silently puts
the Windows certificate store back in the TLS path and the self-test will say so.

## Build the executable

```bat
build.bat            -> dist\AIPosScale\AIPosScale.exe   (recommended, fast start-up)
build.bat /onefile   -> dist\AIPosScale.exe
```

Copy the `dist\AIPosScale` folder to the POS machine. `config.json`, `samples\`,
`aipos.log` and `invoices\` are created next to the exe on first run. The build bundles
the DINOv2 weights (84 MB), so the till needs no Python and no internet.

## First-time setup at the till

1. **Scale** - if the weight shows "Simulated", press *Find my scale* under it. It tries
   every USB HID scale and every COM port and applies whatever answers.
2. **Printer** - Settings (F10) > Printer.
3. **Products** - `data\products_adad.csv` is the list: `product_code,name_fa,price_per_kg`.
   The codes are Adad's product ids, which is what the samples are labelled with. Put a
   copy next to the exe under `data\` to edit names or prices; that copy wins over the
   bundled one. `collection.products` in `config.json` points somewhere else if needed.
4. **Samples** - `collection.root` is where labelled sales are kept and read from
   (`samples\` next to the exe by default). Point it at a folder of Adad's samples and the
   model starts with those; a shop with none starts empty and learns from its first sales.

That is all. There is no camera calibration.

## Daily use

1. Put the pastry (or the box with the order) on the scale.
2. When the weight settles, the camera picture gets a box and a name on what was added,
   and buttons appear under it:
   * **one button** when the model is sure - and with *Add the pastry by itself when the
     model is sure* ticked in Settings (the default) it is billed without a tap;
   * **two or three buttons** when it is not: tap the right one.
   * If the right pastry is not among them, type part of its name in the search box and
     pick it from the list (double-click, or *Add the selected product*).
3. Add the next pastry on top: only the weight that was added is billed.
4. A wrong line is corrected by tapping the right product before the next item goes on:
   the invoice line and the saved sample both change.
5. **Checkout & Print** (F5).

### Introducing and teaching a pastry (F7)

*Teach a pastry* next to the search box. Nothing goes on the invoice while it is open, and
it opens only when the invoice is empty.

1. Choose the pastry, or *New pastry*: a name, a price, and its Adad code if it has one
   (otherwise it gets `N1`, `N2`... which can never clash with an Adad id). Names and prices
   are edited here too; the list is saved as `data\products_adad.csv` next to the exe.
2. Put it on the scale. The picture is taken when the weight settles. Take it off, turn it,
   put it back: each time is one more picture. *Take one more picture* does it without
   lifting, but refuses a picture identical to the last one.
3. Five pictures is the least worth having; show it the way it is sold (in the box, one and
   several). Under the camera it says what the model had taken the pastry for *before*
   learning that picture, which is how to tell when it knows it.
4. A bad picture (a hand, the wrong pastry): select it and *This picture is wrong*. The
   model forgets it; the files stay on disk, marked `rejected`.

Taught pictures make a pastry *suggested*. They do not count towards the 20 samples needed
to bill it without asking, because that rule was measured on real sales spread over days.

### Accuracy and speed

Settings (F10) > *Accuracy* adds up `benchmark.csv`, next to the exe: one row per item with
the three guesses and their percentages, what it turned out to be, whether it was billed by
itself or corrected, the model's time, the time from settled weight to buttons, and the time
the cashier took. "Right" is what was left on the invoice, so a wrong automatic line that
nobody corrected counts as right. The file can be open in Excel meanwhile: rows wait.

Keys: `F7` teaches, `Enter` takes the first suggestion, `Delete` removes the selected line, `F5`
checkout, `F10` settings.

### How sure is "sure"

Each suggestion carries the classifier's probability. Measured on the last six days of
1163 real sales, each judged only from the days before it:

| rule for billing unasked | fires on | right when it fires |
|--------------------------|----------|---------------------|
| probability >= 0.95, >= 5 samples of that product | 41% of sales | 90.8% |
| probability >= 0.99, >= 20 samples (**default**) | 28% of sales | 98.3% |
| probability >= 0.995, >= 50 samples | 16% of sales | 100% (67 sales) |

So the probability is optimistic: "95% sure" was right nine times in ten, which is too
many wrong lines to bill without asking, and the default is stricter. `collection.
auto_min_score`, `auto_min_samples` and `auto_min_margin` move the rule;
`collection.show_until` (0.90) decides how many buttons a doubtful answer gets - the
fewest whose probabilities add up to it.

### Weighing, and catching an order that does not match the invoice

Pastries stay on the scale while the order is built, so the scale should read what the
invoice adds up to. The line under the weight shows both, and turns amber when something
is on the scale that was not billed (a skipped item) and red when something billed was
taken off. Checkout asks before closing an order that is out by more than
`pos.weight_tolerance_kg` (20 g); `pos.block_checkout_on_mismatch = false` turns the
question into a status-bar note.

### Scale protocol
The parser understands the common continuous ASCII formats (`ST,GS,+  1.234kg`,
`+001.234 kg`, `   2.500 kg`, STX-framed frames, terminator-less frames separated by an
idle gap, `g`/`lb` units). For request/response indicators set a *poll command*
(e.g. `W\r\n` or `\x05`). For protocols that send raw digits (`001234` = 1.234 kg) set
*implied decimals* = 3. DTR and RTS are asserted on open because many indicators only
transmit when the PC side is ready. An unstable (moving) weight is always displayed;
"Accept stable readings only" controls whether it may be *invoiced*, not whether it is shown.

### Receipt printing
`image` mode renders the receipt with Pillow and sends it as an ESC/POS raster, so Persian
text prints correctly on any ESC/POS printer. `text` mode sends plain ESC/POS text for
Latin receipts. Transports: any Windows printer (RAW spool) or a serial COM printer.

## Remote support, for a till you cannot walk up to

A POS terminal lives in a shop, behind a router nobody controls, and the person who has
to fix it is usually somewhere else. Switched on, the app posts a snapshot of itself to a
service you run, every ten minutes by default: whether the camera is working and which
picture formats it tried, what the scale reads, the exact banner on the screen and why
the till is refusing to sell, the invoice, the catalogue size, the tail of the log and a
small picture of the camera view.

The address and the device key are baked into the build, in
[`support_config.py`](support_config.py), so a till installed in a shop starts reporting
with nothing typed in. **Settings > Remote support** shows which address is in use, lists
exactly what leaves the machine with each part switchable on its own, and lets a
particular till be pointed elsewhere or switched off without a new build. Blank out
`support_config.py` and a build sends nothing until somebody fills the settings in.

A token inside a shipped executable is not really a secret - anyone with the exe can read
it out. That is why the service has two keys: the one in the build only lets a till post
its own status, and cannot read another till, open the dashboard, or queue an action. The
admin token that can do those things never leaves the server.

TLS is verified against a CA bundle shipped with the app (`certifi`), not the machine's
certificate store. This is not belt-and-braces: Python on Windows reads only the roots
already cached in the Windows store and, unlike a browser, never triggers Windows' fetch
-this-root-on-demand update, so a till that has never pulled down the relevant root fails
to verify a perfectly good certificate while the same URL opens fine in Edge on that same
machine. Point `support.ca_file` at your own bundle if you terminate TLS yourself.

Check it on the till itself with `python app.py --selftest` (or `AIPosScale.exe
--selftest`): the *remote support* section names the address in use, says whether the
key came from the build or from `config.json`, prints which certificate bundle is
trusted, and reports whether the service actually answered. It only pings `/healthz`, so
running a self-test does not register the machine as a till. If `certifi` is missing it
says so and fails the self-test, because that silently puts the Windows certificate store
back in the path - which is what broke the channel in the first place.

The service can also queue a short list of support actions, which the till picks up at
its next check-in: `ping, snapshot, selftest, find_camera, find_scale, restart_camera,
restart_scale, diagnostics, logs, get_setting, set_setting, screenshot`. That list is
closed. **This is not a remote shell and must not become one** - there is no "run this
command", no download-and-execute, and `set_setting` only accepts a key that already
exists. A till handles money; a general-purpose backdoor on one is a liability for
whoever installs it, and this fixed list buys nearly all of the usefulness for a small
fraction of the risk. Connections are outbound HTTPS only (plain HTTP is refused unless
it is the loopback), nothing listens on a port, and `allow_actions` turns even the listed
ones off, leaving a report-only channel.

The other end is in [`support_server/`](support_server/): one stdlib-only Python file, no
pip, no virtualenv. `setup-ubuntu.sh` installs it under systemd on the loopback and adds
one `location` block to an nginx site you already have a certificate for, so no new DNS
record and no new certificate are needed:

```bash
sudo ./setup-ubuntu.sh --site /etc/nginx/sites-available/your-site.conf --path /pos
```

It generates two separate tokens - the one the tills carry, and the admin one that the
dashboard and the action queue need - and prints them once. The dashboard is a single
page showing every till, its camera picture, its state, and a button per action.

## Troubleshooting

**The camera picture stutters.** `aipos.log` says why, once a minute while it lasts:
`picture not smooth in the last minute: the window stood still for up to N ms, camera M
fps`. A low camera figure is the camera (often a long exposure in poor light); a long
standstill is this program or a busy machine.

* **The till says the certificate could not be verified.** Check the clock first: a date
  more than a day out fails every certificate. The app trusts its own bundle rather than
  the Windows store, so a stale store is no longer a cause, but a corporate proxy that
  re-signs TLS is - point `support.ca_file` at that proxy's root.
* **A till stopped reporting to the support service.** The dashboard greys out tills that
  have not checked in. Nothing can be done from this end: the channel is outbound only, so
  if the shop's internet is down or the app is closed, somebody has to be there. The till
  keeps the results of any action it ran and sends them when it gets back.
* **The screen says "No camera".** The till stays usable: it drops into manual mode, the
  banner says so, and you can still pick a product from the list and weigh it. Press
  *Try the camera again* next to the pill - it tries every device index on the machine,
  and every picture format, and saves the one that works.
* **The camera "opens but no frames".** That is a camera that answers Windows but will not
  deliver the picture format it was asked for, usually because MJPEG was forced on a camera
  that only does YUY2. The app now tries the device's own format first and only then the
  alternatives, so this should be gone; if it comes back, `AIPosScale.exe --selftest` lists
  every combination it tried, and which device indexes exist.
* **"cameras Windows can see: NONE" in the self-test.** Then the problem is below the app:
  the camera is unplugged, has no driver, or is not a standard USB camera at all. Check
  Device Manager first - nothing in the app can fix a camera Windows cannot see.
* **The scale says "Simulated" and there is no COM port set.** Press *Find my scale* under
  the weight. It tries every USB HID scale and every COM port at the usual baud rates, and
  applies whatever answers.
* **The scale is connected and the test says OK, but no weight appears.** Look at the
  status pill under the weight. `Simulated (COM3: simulation is ON...)` in amber means the
  app is on the simulator: press *Use the real scale COM3*. `Connected, no data` means the
  port is open but silent, so check the baud rate, the cable and whether the indicator needs
  a poll command. `Connected, data not understood` means bytes arrive that the parser cannot
  read: open Settings > Scale > *Start monitor*, press *Copy report* and send it on.
* **No name appears on the picture.** Look at the left of the status bar. *Loading AI
  model* for more than a minute, or *AI model failed to load*, means the DINOv2 weights
  are missing from `models\` (see `aipos.log`); the till still sells from the list. With
  no samples yet there is nothing to suggest from: pick from the list and it learns.
* **A pastry is named as another one.** Tap the right one - that corrects the invoice and
  is what teaches the model. Pastries with fewer than about five samples are rarely
  named right, and a closed or dark box cannot be named at all: what the camera cannot
  see, no model can.
* **The name shown does not match the product.** The product list must be keyed by the
  same ids the samples are labelled with. For Adad's samples that is Adad's product *id*,
  not its product code (some codes are another product's id).
* **Windows restarts by itself.** A user-mode program cannot restart Windows. Run
  `AIPosScale.exe --selftest`; the *system* section of `selftest_report.txt` lists the recent
  shutdown events: ID 41 or 6008 = power loss, hard reset or overheating, ID 1001 = blue
  screen (a driver, typically the camera or the USB-serial adapter), ID 1074 = a program
  asked for the restart (Windows Update). `crash_history.txt` records every session that did
  not end cleanly.
* **The camera shows OPENCV, not RTK.** Expected, see below.

## How recognition works, and why

Every settled weight increase is one addition: frames from before it and frames from
after it (`collection.py`). The region that changed between the two is the new item.
`suggest.py` embeds that crop and the whole after-frame with DINOv2 ViT-S/14
(`dino_engine.py`), and a linear classifier over the labelled samples on disk ranks the
products. The classifier is retrained in the background after every confirmed sale
(a few seconds for ~1200 samples), so the till improves as it is used.

DINOv2 is written out in PyTorch in `dino_engine.py` and loads the official
`dinov2_vits14_pretrain.pth` with `strict=True`; its output is identical to torch.hub's
model, and torchvision is not needed (PyInstaller does not bundle its C++ extension
reliably).

On 1237 real labelled sales from the pastry counter (30 Nov - 13 Dec 2026), each day
judged only against the days before it, the product was named first / within three:

| model | products with >=5 earlier samples | all sales |
|-------|-----------------------------------|-----------|
| DINOv2-S + classifier (what the app uses) | 76% / 87% | 53% / 64% |
| MobileNetV2 + classifier | 68% / 82% | 46% / 57% |
| MobileNetV2, nearest sample | 53% / 74% | 34% / 49% |

CLIP ViT-B/32 and EfficientNet-B0 were no better than MobileNetV2. "All sales" is lower
because most of the 137 products still have fewer than five samples. Looking only at the
changed region or only at the whole picture made about one point of difference, which is
why no tray outline is needed. Darkening the test pictures by 70% and adding noise cost
five points first / none within three: lighting is not the weak point, the number of
samples per product is.

An earlier version outlined the tray, compared each frame with a stored empty-tray
picture to cut out up to five loose objects, and matched them against items trained one
by one in a dialog. It needed setting up at every till, and a packed order (a box over
the tray edge, covering most of it) read as a hand or a lighting change. It was removed;
git history has it.

## Speed

One sale is two passes through DINOv2-S (the change crop and the whole frame): about
170 ms on an i5-4570 with one thread. `ai.num_threads` is 1 because that is the fastest
setting on small POS CPUs. The status bar shows how long the last suggestion took, and
`aipos.log` has a `suggestion for ... in N ms` line per sale.

## Notes on the Realtek SDK

* `RTKCamSDK.dll` exports `RTKCam_*` functions; the `T_fRTKCam_*` identifiers are the
  function-pointer typedefs Realtek's sample uses after `GetProcAddress`. The wrapper
  exposes both names.
* The DLL is **32-bit** and only wraps DirectShow. PyTorch exists only for 64-bit Python, so
  the 64-bit build reaches the same UVC camera through OpenCV instead. Nothing is lost: the
  SDK contains no recognition features at all. The ctypes binding is complete and is used
  when the application runs under a 32-bit interpreter.
* The prototypes were reverse-engineered from the DLL (no header ships with it); see the
  docstring of `rtk_camera.py`.

## Data files

* `config.json` - all settings. One written by an older build is cleaned on first start
  (`settings_manager._migrate`): the tray and trained-item settings are dropped.
* `samples/<day>/<id>/` - one labelled sale: `before_*.jpg`, `after_*.jpg`, `meta.json`
  and the cached embedding. This is the model's whole memory; back it up, not a model file.
* `invoices/` - one JSON per invoice + `counter.json`.
* `aipos.log`, `crash_history.txt`, `selftest_report.txt` - diagnostics.
* `aipos_diagnostics_*.zip` - collected on request through remote support (camera frame,
  settings, log; no personal or payment data).

## The add-on for Adad

`pastry_service.py` is the same recognition without a window, camera or scale: Adad's pastry counter starts
it and talks to it over stdin/stdout (the messages are listed at the top of the file). It runs the network with
ONNX Runtime instead of PyTorch, and learns from Adad's own `training_samples` folder after every sale.

`build_pastry_ai.bat` tests it, packs it into `dist-ai\adad-pastry-ai\`, tests the packed program, and makes
`dist-ai\adad-pastry-ai-setup-<version>.exe`. Adad finds it through `HKLM\SOFTWARE\Bans\AdadPastryAI`.
Its log is `%LOCALAPPDATA%\AdadPastryAI\pastry-ai.log`.
