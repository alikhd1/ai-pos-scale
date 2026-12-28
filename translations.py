"""
translations.py
---------------
Minimal bilingual (English / Persian) string table for the GUI.

``tr("key")`` returns the text for the active language and falls back to the
English text, then to the key itself, so a missing translation never crashes
the application.
"""
from __future__ import annotations

_LANG = "en"

STRINGS = {
    # ---- window / general ----
    "app_title": ("AI POS Scale", "ترازوی هوشمند فروشگاهی"),
    "camera_panel": ("AI Camera", "دوربین هوشمند"),
    "invoice_panel": ("Sales Invoice", "فاکتور فروش"),
    "settings": ("Settings", "تنظیمات"),
    "ok": ("OK", "تأیید"),
    "close": ("Close", "بستن"),
    "apply": ("Apply", "اعمال"),
    "yes": ("Yes", "بله"),
    "no": ("No", "خیر"),
    "error": ("Error", "خطا"),
    "info": ("Information", "اطلاعات"),
    "confirm": ("Confirm", "تأیید"),
    "name": ("Name", "نام"),
    "price_per_kg": ("Price / Kg", "قیمت هر کیلو"),
    "samples": ("Samples", "نمونه‌ها"),
    "loading_model": ("Loading AI model...", "بارگذاری مدل هوش مصنوعی..."),
    "model_failed": ("AI model failed to load", "بارگذاری مدل هوش مصنوعی ناموفق بود"),

    # ---- camera / recognition ----
    "no_camera": ("No camera", "دوربین در دسترس نیست"),
    "camera_backend": ("Camera", "دوربین"),
    "confidence": ("Confidence", "اطمینان"),

    # ---- scale ----
    "weight": ("Weight", "وزن"),
    "kg": ("kg", "کیلوگرم"),
    "scale_status": ("Scale", "ترازو"),
    "scale_simulated": ("Simulated", "شبیه‌سازی"),
    "scale_connected": ("Connected", "متصل"),
    "scale_disconnected": ("Disconnected", "قطع"),
    "scale_unstable": ("Unstable", "ناپایدار"),
    "simulated_weight": ("Simulated weight (kg)", "وزن شبیه‌سازی‌شده (کیلوگرم)"),

    # ---- invoice ----
    "col_item": ("Item", "کالا"),
    "col_weight": ("Weight (kg)", "وزن (کیلوگرم)"),
    "col_price": ("Price/Kg", "قیمت هر کیلو"),
    "col_total": ("Total", "جمع"),
    "delete_row": ("Delete Row", "حذف ردیف"),
    "clear_invoice": ("Clear", "پاک کردن"),
    "checkout": ("Checkout & Print", "تسویه و چاپ"),
    "grand_total": ("Grand Total", "جمع کل"),
    "invoice_empty": ("Invoice is empty.", "فاکتور خالی است."),
    "clear_confirm": ("Remove all rows from the invoice?", "همه ردیف‌های فاکتور حذف شوند؟"),
    "checkout_done": ("Invoice #{number} saved. Total: {total}", "فاکتور شماره {number} ذخیره شد. جمع: {total}"),
    "print_failed": ("Printing failed: {error}", "چاپ ناموفق بود: {error}"),
    "printed": ("Receipt sent to printer.", "رسید به چاپگر ارسال شد."),
    "invoice_no": ("Invoice", "فاکتور"),
    "date": ("Date", "تاریخ"),
    "items": ("Items", "اقلام"),
    "receipt_kg": ("Kg", "کیلو"),
    "currency_decimals": ("Currency decimals", "اعشار قیمت"),

    # ---- settings dialog ----
    "tab_general": ("General", "عمومی"),
    "tab_camera": ("Camera & AI", "دوربین و هوش مصنوعی"),
    "tab_scale": ("Scale", "ترازو"),
    "tab_printer": ("Printer", "چاپگر"),
    "language": ("Language", "زبان"),
    "store_name": ("Store name", "نام فروشگاه"),
    "currency": ("Currency", "واحد پول"),
    "auto_add": ("Add the pastry by itself when the model is sure", "وقتی مدل مطمئن است، شیرینی را خودکار اضافه کن"),
    "auto_min_score": ("...sure means at least", "...مطمئن یعنی دست‌کم"),
    "sell_pick": ("Add the selected product", "افزودن کالای انتخاب‌شده"),
    "model_status": ("AI: {samples} samples of {products} pastries", "هوش مصنوعی: {samples} نمونه از {products} شیرینی"),
    "restart_note": ("Some changes apply after the dialog is closed.", "برخی تغییرات پس از بستن پنجره اعمال می‌شوند."),
    "backend": ("Backend", "درگاه دوربین"),
    "device_index": ("Device index", "شماره دستگاه"),
    "resolution": ("Resolution", "وضوح تصویر"),
    "mirror": ("Mirror image", "آینه کردن تصویر"),
    "rotate": ("Rotate", "چرخش"),
    "video_file": ("Video file (virtual camera)", "فایل ویدیو (دوربین مجازی)"),
    "browse": ("Browse...", "انتخاب..."),
    "com_port": ("COM port", "پورت COM"),
    "scan_ports": ("Scan", "جستجو"),
    "baudrate": ("Baud rate", "سرعت (Baud)"),
    "data_bits": ("Data bits", "بیت داده"),
    "parity": ("Parity", "توازن"),
    "stop_bits": ("Stop bits", "بیت توقف"),
    "poll_command": ("Poll command (optional)", "فرمان درخواست وزن (اختیاری)"),
    "unit": ("Unit", "واحد"),
    "implied_decimals": ("Implied decimals", "اعشار ضمنی"),
    "stable_only": ("Accept stable readings only", "فقط وزن ثابت پذیرفته شود"),
    "printer_interface": ("Interface", "نوع اتصال"),
    "printer_name": ("Windows printer", "چاپگر ویندوز"),
    "paper_width": ("Paper width", "عرض کاغذ"),
    "print_mode": ("Print mode", "حالت چاپ"),
    "header_text": ("Header text", "متن سربرگ"),
    "footer_text": ("Footer text", "متن پابرگ"),
    "cut_paper": ("Cut paper after receipt", "برش کاغذ پس از رسید"),
    "print_test": ("Print Test Receipt", "چاپ رسید آزمایشی"),
    "print_test_ok": ("Test receipt sent.", "رسید آزمایشی ارسال شد."),
    "enable_printer": ("Enable printer", "فعال‌سازی چاپگر"),
    "mode_image": ("Image (any language)", "تصویری (همه زبان‌ها)"),
    "mode_text": ("Text (ESC/POS, Latin only)", "متنی (ESC/POS، فقط لاتین)"),
    "iface_windows": ("Windows printer (spooler)", "چاپگر ویندوز"),
    "iface_serial": ("Serial COM", "سریال COM"),
    "iface_file": ("File (debug)", "فایل (اشکال‌زدایی)"),
    "iface_none": ("None", "هیچ"),
    "backend_auto": ("Auto (RTK SDK, then OpenCV)", "خودکار (RTK SDK سپس OpenCV)"),
    "backend_rtk": ("RTKCam SDK only", "فقط RTKCam SDK"),
    "backend_opencv": ("OpenCV only", "فقط OpenCV"),
    "settings_saved": ("Settings saved.", "تنظیمات ذخیره شد."),

    # ---- tray area / empty tray ----

    # ---- manual training ----

    # ---- scale diagnostics ----
    "serial_monitor": ("Serial monitor", "مانیتور سریال"),
    "start_monitor": ("Start monitor", "شروع مانیتور"),
    "stop_monitor": ("Stop monitor", "توقف مانیتور"),
    "diagnose_scale": ("Diagnose (auto-detect)", "عیب‌یابی خودکار"),
    "apply_suggestion": ("Apply suggested settings", "اعمال تنظیمات پیشنهادی"),
    "scale_no_data": ("Connected, no data", "متصل، بدون داده"),
    "scale_bad_data": ("Connected, data not understood", "متصل، داده ناشناخته"),
    "scale_connecting": ("Connecting", "در حال اتصال"),
    "scale_hold": ("Hold last weight (s)", "نگه‌داشتن آخرین وزن (ثانیه)"),
    "copy_report": ("Copy report", "کپی گزارش"),
    "report_copied": ("Report copied to clipboard.", "گزارش در کلیپ‌بورد کپی شد."),
    "diag_running": ("Diagnosing, please wait...", "در حال عیب‌یابی، لطفاً صبر کنید..."),

    # ---- scale mode / stability ----
    "scale_sim_overrides_port": ("simulation is ON, the port is ignored", "شبیه‌سازی روشن است، پورت نادیده گرفته می‌شود"),
    "scale_stale_data": ("Connected, weight is stale", "متصل، وزن قدیمی است"),
    "use_real_scale": ("Use the real scale {port}", "استفاده از ترازوی واقعی {port}"),
    "sim_unticked": ("hardware answered, simulation switched off", "سخت‌افزار پاسخ داد، شبیه‌سازی خاموش شد"),

    # ---- multi-object detection ----
    "multi_item_mode": ("When several products are on the tray", "وقتی چند کالا روی سینی است"),

    # ---- training ----

    # ---- scale source ----
    "scale_source": ("Scale connection", "نوع اتصال ترازو"),
    "source_auto": ("Automatic (USB scale, then COM port)", "خودکار (ترازوی USB، سپس پورت COM)"),
    "source_hid": ("USB scale (HID)", "ترازوی USB (HID)"),
    "source_serial": ("Serial COM port", "پورت سریال COM"),
    "source_simulate": ("Simulation (no hardware)", "شبیه\u200cسازی (بدون سخت\u200cافزار)"),
    "hid_device": ("USB scale device", "دستگاه ترازوی USB"),
    "hid_none": ("no USB scale found", "ترازوی USB پیدا نشد"),
    "tab_support": ("Remote support", "پشتیبانی از راه دور"),
    "support_enabled": ("Send this till's status to a support service",
                        "ارسال وضعیت این صندوق به سرویس پشتیبانی"),
    "support_url": ("Service address (https)", "آدرس سرویس (https)"),
    "support_token": ("Token", "کلید دسترسی"),
    "support_interval": ("Send every (minutes)", "ارسال هر (دقیقه)"),
    "support_frames": ("Include a small picture of the camera view",
                       "ارسال یک تصویر کوچک از نمای دوربین"),
    "support_log": ("Include the tail of the log", "ارسال انتهای فایل گزارش"),
    "support_actions": ("Let the service run support actions (self-test, find camera, change a setting)",
                        "اجازه اجرای کارهای پشتیبانی (خودآزمایی، پیدا کردن دوربین، تغییر یک تنظیم)"),
    "support_builtin": ("This build already knows where to report: {url}. Leave the boxes empty to use it.",
                        "این نسخه از قبل می‌داند کجا گزارش بدهد: {url} — کادرها را خالی بگذارید تا از همان استفاده شود."),
    "support_builtin_token": ("built into this version", "داخل همین نسخه تعریف شده"),
    "support_test": ("Send a test now", "ارسال آزمایشی"),
    "support_ok": ("Sent. The service answered.", "ارسال شد. سرویس پاسخ داد."),
    "support_on": ("Remote support is on, sending to {url}",
                   "پشتیبانی از راه دور روشن است، ارسال به {url}"),
    "support_note": ("Nothing is sent until you fill in both the address and the token. The till only "
                     "sends, never listens, and the service can only ask for the fixed list of support "
                     "actions - it cannot run commands on this computer.",
                     "تا وقتی آدرس و کلید را وارد نکنید هیچ چیزی ارسال نمی‌شود. صندوق فقط ارسال می‌کند و "
                     "هرگز پورتی باز نمی‌کند، و سرویس فقط می‌تواند همان فهرست ثابت کارهای پشتیبانی را "
                     "درخواست کند — امکان اجرای دستور روی این کامپیوتر وجود ندارد."),
    "already_running": ("AI POS Scale is already running on this computer.\n\nUse the window that is "
                        "already open. Two copies would fight over the camera and could damage the "
                        "product database.",
                        "برنامه از قبل روی این کامپیوتر در حال اجراست.\n\nاز همان پنجره‌ای که باز است "
                        "استفاده کنید. دو نسخه هم‌زمان سر دوربین با هم تداخل می‌کنند و ممکن است به "
                        "دیتابیس کالاها آسیب بزنند."),
    "collect_search": ("Search", "جستجو"),
    "collect_skip": ("Skip", "رد کردن"),
    "collect_status": ("saved {saved}  ·  uploaded {sent}  ·  waiting to upload {queued}  ·  skipped {skipped}",
                       "ثبت‌شده {saved}  ·  ارسال‌شده {sent}  ·  در صف ارسال {queued}  ·  ردشده {skipped}"),
    "sell_idle": ("Put the pastry on the scale", "شیرینی را روی ترازو بگذارید"),
    "sell_thinking": ("Added {grams:.0f} g - recognising...", "{grams:.0f} گرم اضافه شد — در حال تشخیص..."),
    "sell_pending": ("{grams:.0f} g - which pastry is it?", "{grams:.0f} گرم — کدام شیرینی است؟"),
    "sell_added": ("Added to the invoice: {name} {grams:.0f} g", "به فاکتور اضافه شد: {name} {grams:.0f} گرم"),
    "sell_auto": ("Added automatically: {name} {grams:.0f} g - wrong? choose the right one",
                  "خودکار اضافه شد: {name} {grams:.0f} گرم — اشتباه است؟ درستش را انتخاب کنید"),
    "sell_changed": ("Changed to {name}", "تغییر کرد به {name}"),
    # ---- how well it recognises ----
    "tab_benchmark": ("Accuracy", "دقت و سرعت"),
    "bench_period": ("Period", "بازه"),
    "bench_today": ("Today", "امروز"),
    "bench_week": ("Last 7 days", "۷ روز اخیر"),
    "bench_all": ("All", "همه"),
    "bench_band": ("{band} samples known", "با {band} نمونه"),
    "bench_n": ("Items", "تعداد"),
    "bench_top1": ("First right", "حدس اول"),
    "bench_top3": ("In first 3", "در ۳ حدس"),
    "bench_auto": ("By itself", "خودکار"),
    "bench_auto_right": ("Uncorrected", "بی‌اصلاح"),
    "bench_model": ("Model ms", "مدل ms"),
    "bench_wait": ("Buttons ms", "دکمه ms"),
    "bench_confirm": ("Cashier s", "کاربر s"),
    "bench_note": ("Right means what was left on the invoice: a wrong automatic line that nobody corrected counts "
                   "as right. Times are medians. Every item is a row in this file:",
                   "«درست» یعنی چیزی که در فاکتور مانده است؛ اگر برنامه خودکار اشتباه اضافه کند و کسی اصلاح نکند، "
                   "درست حساب می‌شود. «دکمه» یعنی از نشستن وزن تا آمدن دکمه‌ها و «کاربر» یعنی زمان انتخاب او. زمان‌ها میانه هستند. ریز هر تشخیص در این فایل است:"),
    # ---- introducing and teaching a pastry ----
    "teach_open": ("Teach a pastry (F7)", "معرفی شیرینی (F7)"),
    "teach_title": ("Introduce and teach a pastry", "معرفی و آموزش شیرینی"),
    "teach_new": ("New pastry", "شیرینی جدید"),
    "teach_edit": ("Edit", "ویرایش"),
    "teach_code": ("Adad code", "کد در Adad"),
    "teach_code_hint": ("optional", "اختیاری"),
    "teach_need_name": ("Enter a name.", "نام شیرینی را بنویسید."),
    "teach_exists": ("Already in the list: {name} (code {code})", "از قبل در فهرست هست: {name} (کد {code})"),
    "teach_row": ("{name}  -  {n} pictures", "{name}  —  {n} عکس"),
    "teach_choose": ("Choose a pastry from the list, or add a new one",
                     "شیرینی را از فهرست انتخاب کنید یا «شیرینی جدید» را بزنید"),
    "teach_ready": ("Put \"{name}\" on the scale - the picture is taken by itself",
                    "«{name}» را روی ترازو بگذارید؛ عکس خودکار گرفته می‌شود"),
    "teach_saved": ("\"{name}\" saved. Take it off, turn it, and put it back",
                    "عکس «{name}» ثبت شد. بردارید، بچرخانید و دوباره بگذارید"),
    "teach_shot": ("Take one more picture", "یک عکس دیگر بگیر"),
    "teach_same": ("Same picture as the last one - turn or move the pastry first",
                   "این همان عکس قبلی است؛ اول شیرینی را بچرخانید یا جابه‌جا کنید"),
    "teach_empty": ("The scale is empty - put the pastry on it", "ترازو خالی است؛ شیرینی را روی آن بگذارید"),
    "teach_more": ("{n} of {goal} pictures", "{n} از {goal} عکس"),
    "teach_enough": ("{n} pictures - enough to be suggested; more makes it better",
                     "{n} عکس — برای پیشنهاد کافی است؛ بیشتر، بهتر"),
    "teach_knew": ("The model already recognised it: {name} {pct:.0f}%", "مدل خودش درست شناخت: {name} {pct:.0f}٪"),
    "teach_guessed": ("The model took it for: {name} {pct:.0f}% - it is learning this picture now",
                      "مدل فکر کرد: {name} {pct:.0f}٪ — حالا از این عکس یاد می‌گیرد"),
    "teach_reject": ("This picture is wrong", "این عکس اشتباه است"),
    "teach_reject_ask": ("Stop learning from the selected picture?", "مدل دیگر از عکس انتخاب‌شده یاد نگیرد؟"),
    "teach_invoice_open": ("Finish or clear the invoice first, then teach.",
                           "اول فاکتور را تمام یا پاک کنید، بعد آموزش بدهید."),
    "camera_dead": ("No camera - the till is in manual mode, pick products from the list",
                    "دوربین کار نمی‌کند — صندوق در حالت دستی است؛ کالا را از فهرست انتخاب کنید"),
    "camera_retry": ("Try the camera again", "تلاش دوباره برای دوربین"),
    "find_camera": ("Find my camera", "پیدا کردن دوربین"),
    "find_camera_running": ("Trying every camera on this machine, please wait...",
                            "همه دوربین‌های این دستگاه آزمایش می‌شوند، لطفاً صبر کنید..."),
    "find_camera_found": ("Found a working camera: {description}", "دوربین سالم پیدا شد: {description}"),
    "find_camera_none": ("No camera produced a picture. Check the cable, and that no other program "
                         "(Camera app, Skype, browser) is holding it open.",
                         "هیچ دوربینی تصویر نداد. کابل را بررسی کنید و مطمئن شوید برنامه دیگری "
                         "(برنامه Camera، اسکایپ، مرورگر) آن را اشغال نکرده باشد."),
    "find_scale": ("Find my scale", "پیدا کردن ترازو"),
    "find_scale_running": ("Searching every port and USB device, please wait...",
                           "در حال جستجوی همه پورت\u200cها و دستگاه\u200cهای USB، لطفاً صبر کنید..."),
    "find_scale_found": ("Found: {label}", "پیدا شد: {label}"),
    "find_scale_none": ("No scale answered. Check power, cable and that no other program uses the port.",
                        "هیچ ترازویی پاسخ نداد. برق، کابل و اینکه برنامه دیگری پورت را اشغال نکرده باشد را بررسی کنید."),
    "scale_via": ("via {source}", "از طریق {source}"),

    # ---- weight and the invoice ----
    "tray_weight": ("On the tray", "روی سینی"),
    "invoiced_weight": ("On the invoice", "در فاکتور"),
    "new_weight": ("New item", "کالای جدید"),
    "weighing_mode": ("Weighing", "روش توزین"),
    "weight_missing": ("The tray holds {diff} less than the invoice", "سینی {diff} کمتر از فاکتور است"),
    "weight_matches": ("Tray matches the invoice", "وزن سینی با فاکتور مطابقت دارد"),
    "checkout_mismatch": ("The tray does not match the invoice ({diff}). Check the items before finishing.",
                          "وزن سینی با فاکتور مطابقت ندارد ({diff}). قبل از پایان، کالاها را بررسی کنید."),
    "checkout_anyway": ("Finish anyway", "به هر حال پایان بده"),
    "weight_tolerance": ("Allowed difference (kg)", "اختلاف مجاز (کیلوگرم)"),
    "block_mismatch": ("Block checkout when the tray does not match", "جلوگیری از تسویه وقتی وزن مطابقت ندارد"),

    # ---- similar items ----

    # ---- performance ----


    # ---- camera backend ----
    "rtk_note": ("RTKCamSDK.dll is 32-bit and cannot be loaded inside this 64-bit application; the same camera is used through OpenCV.",
                 "فایل RTKCamSDK.dll سی‌ودو بیتی است و در این برنامه‌ی ۶۴ بیتی بارگذاری نمی‌شود؛ همان دوربین از طریق OpenCV استفاده می‌شود."),
    "rtk_fallback_status": ("RTK SDK unavailable (32-bit DLL); camera via OpenCV", "SDK دوربین در دسترس نیست (DLL سی‌ودو بیتی)؛ دوربین از طریق OpenCV"),
    "unclean_shutdown": ("The previous session ended unexpectedly (Windows restart or crash). Run --selftest for details.",
                         "اجرای قبلی به‌طور غیرمنتظره پایان یافت (ری‌استارت ویندوز یا خطا). برای جزئیات selftest را اجرا کنید."),
}


def set_language(lang: str) -> None:
    global _LANG
    _LANG = "fa" if str(lang).lower().startswith("fa") else "en"


def get_language() -> str:
    return _LANG


def is_rtl() -> bool:
    return _LANG == "fa"


def tr(key: str, **fmt) -> str:
    entry = STRINGS.get(key)
    if entry is None:
        text = key
    else:
        text = entry[1] if _LANG == "fa" else entry[0]
        if not text:
            text = entry[0]
    if fmt:
        try:
            text = text.format(**fmt)
        except (KeyError, IndexError):
            pass
    return text
