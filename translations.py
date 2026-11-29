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
    "cancel": ("Cancel", "انصراف"),
    "close": ("Close", "بستن"),
    "save": ("Save", "ذخیره"),
    "apply": ("Apply", "اعمال"),
    "yes": ("Yes", "بله"),
    "no": ("No", "خیر"),
    "error": ("Error", "خطا"),
    "warning": ("Warning", "هشدار"),
    "info": ("Information", "اطلاعات"),
    "confirm": ("Confirm", "تأیید"),
    "delete": ("Delete", "حذف"),
    "edit": ("Edit", "ویرایش"),
    "name": ("Name", "نام"),
    "price_per_kg": ("Price / Kg", "قیمت هر کیلو"),
    "samples": ("Samples", "نمونه‌ها"),
    "loading_model": ("Loading AI model...", "بارگذاری مدل هوش مصنوعی..."),
    "model_ready": ("AI model ready", "مدل هوش مصنوعی آماده است"),
    "model_failed": ("AI model failed to load", "بارگذاری مدل هوش مصنوعی ناموفق بود"),

    # ---- camera / recognition ----
    "no_camera": ("No camera", "دوربین در دسترس نیست"),
    "camera_backend": ("Camera", "دوربین"),
    "place_item": ("Place an item on the scale", "کالا را روی ترازو قرار دهید"),
    "unknown_item": ("Unknown item", "کالای ناشناس"),
    "confidence": ("Confidence", "اطمینان"),
    "train_new_item": ("Train New Item", "آموزش کالای جدید"),
    "add_angle_sample": ("Add Angle Sample", "افزودن نمونه از زاویه دیگر"),
    "manage_items": ("Manage Items", "مدیریت کالاها"),
    "training": ("Training", "آموزش"),
    "training_progress": ("Capturing sample {done} / {total}", "ثبت نمونه {done} از {total}"),
    "training_hint": ("Slowly rotate the item while samples are captured.",
                      "در حین ثبت نمونه‌ها، کالا را به‌آرامی بچرخانید."),
    "training_done": ("Item '{name}' trained with {count} samples.",
                      "کالای «{name}» با {count} نمونه آموزش داده شد."),
    "training_failed": ("Training failed: {error}", "آموزش ناموفق بود: {error}"),
    "start": ("Start", "شروع"),
    "item_name": ("Item name", "نام کالا"),
    "sample_count": ("Samples to capture", "تعداد نمونه"),
    "select_item": ("Select item", "انتخاب کالا"),
    "no_items_trained": ("No items trained yet. Use 'Train New Item' first.",
                         "هنوز کالایی آموزش داده نشده است. ابتدا «آموزش کالای جدید» را بزنید."),
    "invalid_name": ("Please enter an item name.", "لطفاً نام کالا را وارد کنید."),
    "invalid_price": ("Please enter a valid price.", "لطفاً قیمت معتبر وارد کنید."),
    "delete_item_confirm": ("Delete item '{name}' and all its samples?",
                            "کالای «{name}» و همه نمونه‌های آن حذف شود؟"),
    "items_count": ("{count} items", "{count} کالا"),

    # ---- scale ----
    "weight": ("Weight", "وزن"),
    "kg": ("kg", "کیلوگرم"),
    "scale_status": ("Scale", "ترازو"),
    "scale_simulated": ("Simulated", "شبیه‌سازی"),
    "scale_connected": ("Connected", "متصل"),
    "scale_disconnected": ("Disconnected", "قطع"),
    "scale_stable": ("Stable", "ثابت"),
    "scale_unstable": ("Unstable", "ناپایدار"),
    "simulated_weight": ("Simulated weight (kg)", "وزن شبیه‌سازی‌شده (کیلوگرم)"),
    "zero_weight": ("Weight is zero. Place the item on the scale.",
                    "وزن صفر است. کالا را روی ترازو قرار دهید."),

    # ---- invoice ----
    "add_to_invoice": ("Add to Invoice", "افزودن به فاکتور"),
    "add_manual": ("Add manually", "افزودن دستی"),
    "col_item": ("Item", "کالا"),
    "col_weight": ("Weight (kg)", "وزن (کیلوگرم)"),
    "col_price": ("Price/Kg", "قیمت هر کیلو"),
    "col_total": ("Total", "جمع"),
    "col_action": ("", ""),
    "delete_row": ("Delete Row", "حذف ردیف"),
    "clear_invoice": ("Clear", "پاک کردن"),
    "checkout": ("Checkout & Print", "تسویه و چاپ"),
    "grand_total": ("Grand Total", "جمع کل"),
    "invoice_empty": ("Invoice is empty.", "فاکتور خالی است."),
    "clear_confirm": ("Remove all rows from the invoice?", "همه ردیف‌های فاکتور حذف شوند؟"),
    "checkout_done": ("Invoice #{number} saved. Total: {total}", "فاکتور شماره {number} ذخیره شد. جمع: {total}"),
    "print_failed": ("Printing failed: {error}", "چاپ ناموفق بود: {error}"),
    "printed": ("Receipt sent to printer.", "رسید به چاپگر ارسال شد."),
    "no_item_detected": ("No item recognised. Pick one manually.", "کالایی شناسایی نشد. به‌صورت دستی انتخاب کنید."),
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
    "auto_add": ("Auto-add recognised item when weight is stable", "افزودن خودکار کالای شناسایی‌شده هنگام ثبات وزن"),
    "restart_note": ("Some changes apply after the dialog is closed.", "برخی تغییرات پس از بستن پنجره اعمال می‌شوند."),
    "backend": ("Backend", "درگاه دوربین"),
    "device_index": ("Device index", "شماره دستگاه"),
    "resolution": ("Resolution", "وضوح تصویر"),
    "mirror": ("Mirror image", "آینه کردن تصویر"),
    "rotate": ("Rotate", "چرخش"),
    "roi_size": ("Target area size", "اندازه ناحیه هدف"),
    "threshold": ("Confidence threshold", "حد آستانه اطمینان"),
    "smoothing": ("Smoothing frames", "فریم‌های هموارسازی"),
    "train_samples": ("Samples per training", "نمونه در هر آموزش"),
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
    "simulate_scale": ("Simulate scale (no hardware)", "شبیه‌سازی ترازو (بدون سخت‌افزار)"),
    "test_scale": ("Test Scale Connection", "تست اتصال ترازو"),
    "scale_test_ok": ("Scale OK: {weight} kg  (raw: {raw})", "ترازو سالم است: {weight} کیلوگرم (خام: {raw})"),
    "scale_test_fail": ("Scale test failed: {error}", "تست ترازو ناموفق: {error}"),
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
    "tray_calibrate": ("Tray Area", "ناحیه سینی"),
    "tray_calibrate_title": ("Calibrate tray area", "تعیین ناحیه سینی"),
    "tray_hint_poly": ("Click on the image to add corner points around the tray. Drag a point to move it; right-click removes the last point.",
                       "روی تصویر کلیک کنید تا نقاط دور سینی اضافه شوند. برای جابه‌جایی، نقطه را بکشید؛ کلیک راست آخرین نقطه را حذف می‌کند."),
    "tray_hint_rect": ("Drag a rectangle around the tray.", "با کشیدن ماوس، مستطیلی دور سینی رسم کنید."),
    "mode_polygon": ("Polygon", "چندضلعی"),
    "mode_rect": ("Rectangle", "مستطیل"),
    "mask_outside": ("Grey out the area outside the tray", "بیرون سینی خاکستری شود"),
    "reset_default": ("Reset", "بازنشانی"),
    "model_view": ("What the model sees", "تصویر ورودی مدل"),
    "tray_saved": ("Tray area saved. Items trained before may need re-training. Capture the empty tray again.",
                   "ناحیه سینی ذخیره شد. کالاهای قبلی ممکن است نیاز به آموزش مجدد داشته باشند. سینی خالی را دوباره ثبت کنید."),
    "tray_points_needed": ("Add at least 3 points or draw a rectangle (or Reset for the default square).",
                           "حداقل ۳ نقطه اضافه کنید یا مستطیل بکشید (یا بازنشانی برای مربع پیش‌فرض)."),
    "capture_empty_tray": ("Capture Empty Tray", "ثبت سینی خالی"),
    "empty_tray_confirm": ("Remove everything from the tray, then press OK to capture the empty-tray reference.",
                           "همه چیز را از روی سینی بردارید و سپس تأیید را بزنید تا مرجع سینی خالی ثبت شود."),
    "empty_tray_saved": ("Empty-tray reference saved ({count} samples).", "مرجع سینی خالی ثبت شد ({count} نمونه)."),
    "empty_tray_weight_warning": ("The scale reports weight on the tray. Remove the item first.", "ترازو وزن نشان می‌دهد. ابتدا کالا را بردارید."),
    "tray_empty": ("Tray is empty", "سینی خالی است"),
    "tray_empty_no_ref": ("Empty tray not captured yet", "سینی خالی هنوز ثبت نشده است"),
    "empty_threshold": ("Empty-tray sensitivity", "حساسیت تشخیص سینی خالی"),
    "motion_gate": ("Pause recognition while the image is static (saves CPU)", "توقف تشخیص هنگام ثابت بودن تصویر (کاهش مصرف CPU)"),

    # ---- manual training ----
    "capture_sample": ("Capture Sample", "گرفتن نمونه"),
    "save_item": ("Save Item", "ذخیره کالا"),
    "samples_captured": ("{count} samples captured", "{count} نمونه گرفته شد"),
    "need_samples": ("Capture at least {min} samples from different angles.", "حداقل {min} نمونه از زاویه‌های مختلف بگیرید."),
    "delete_sample": ("Delete selected sample", "حذف نمونه انتخاب‌شده"),
    "auto_capture": ("Auto capture every {ms} ms", "گرفتن خودکار هر {ms} میلی‌ثانیه"),
    "training_blocked_empty": ("The tray looks empty. Capture anyway?", "سینی خالی به نظر می‌رسد. با این حال نمونه گرفته شود؟"),
    "capture_hint": ("Place the item, change its angle, press Capture. Repeat from several angles (Space = capture).",
                     "کالا را بگذارید، زاویه را تغییر دهید و «گرفتن نمونه» را بزنید. از چند زاویه تکرار کنید (کلید Space = گرفتن)."),
    "no_frame": ("No camera frame available.", "تصویری از دوربین در دسترس نیست."),
    "few_samples_confirm": ("Only {count} samples. Save anyway?", "فقط {count} نمونه. با این حال ذخیره شود؟"),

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
    "weight_unstable": ("Weight is not stable yet", "وزن هنوز ثابت نشده است"),
    "scale_mode": ("Scale mode", "حالت ترازو"),
    "sim_unticked": ("hardware answered, simulation switched off", "سخت‌افزار پاسخ داد، شبیه‌سازی خاموش شد"),

    # ---- multi-object detection ----
    "objects_detected": ("{count} objects", "{count} کالا"),
    "one_object": ("1 object", "۱ کالا"),
    "multi_item_block": ("More than one product on the tray. Weigh them separately.",
                         "بیش از یک کالا روی سینی است. جداگانه وزن کنید."),
    "hand_detected": ("Move your hand away from the tray", "دست خود را از روی سینی بردارید"),
    "lighting_changed": ("Lighting changed. Capture the empty tray again.",
                         "نور تغییر کرده است. سینی خالی را دوباره ثبت کنید."),
    "capture_empty_first": ("Capture the empty tray to enable multi-item detection",
                            "برای تشخیص چند کالا، سینی خالی را ثبت کنید"),
    "same_item_qty": ("{count} x {name}", "{count} عدد {name}"),
    "select_object_hint": ("Tap an object in the image to select it", "برای انتخاب، روی کالا در تصویر بزنید"),
    "per_object_recognition": ("Recognise each object separately (recommended)",
                               "تشخیص جداگانه هر کالا (توصیه می‌شود)"),
    "multi_item_mode": ("When several products are on the tray", "وقتی چند کالا روی سینی است"),
    "mode_off": ("Price anyway (old behaviour)", "با همین وضع فاکتور شود (رفتار قبلی)"),
    "mode_interlock": ("Refuse to price a mixed tray", "فاکتور کردن سینی مخلوط ممنوع"),
    "mode_quantity": ("Refuse mixed, count identical items", "مخلوط ممنوع، کالاهای یکسان شمرده شوند"),
    "max_objects": ("Maximum objects per frame", "بیشترین تعداد کالا در هر فریم"),
    "detection_off": ("Object detection off", "تشخیص کالا خاموش"),

    # ---- training ----
    "capture_more_views": ("{done} of {want} views. More views, better accuracy.",
                           "{done} از {want} نما. هر چه نما بیشتر، دقت بالاتر."),
    "capture_blocked_multi": ("More than one object in the frame. Leave only the product you are training.",
                              "بیش از یک کالا در تصویر است. فقط کالایی که آموزش می‌دهید بماند."),
    "capture_blocked_hand": ("Your hand is in the frame. Move it away and capture again.",
                             "دست شما در تصویر است. آن را کنار ببرید و دوباره بگیرید."),
    "object_mode_note": ("Samples are taken from the detected object only.",
                         "نمونه‌ها فقط از خود کالای شناسایی‌شده گرفته می‌شوند."),
    "tray_mode_note": ("No empty-tray reference: samples are taken from the whole tray.",
                       "مرجع سینی خالی وجود ندارد: نمونه‌ها از کل سینی گرفته می‌شوند."),
    "retrain_needed": ("This item was trained on the whole tray. Re-train it for the new per-object accuracy.",
                       "این کالا با تصویر کل سینی آموزش دیده است. برای دقت جدید، دوباره آموزش دهید."),
    "mode_column": ("Mode", "حالت"),
    "learned": ("Learned", "آموخته"),
    "forget_learned": ("Forget learned samples", "حذف نمونه‌های آموخته"),
    "confusable_items": ("These items look alike to the camera: {pairs}",
                         "این کالاها برای دوربین شبیه هم هستند: {pairs}"),
    "reinforced": ("Learned this view of {name}", "این نمای {name} آموخته شد"),
    "learn_manual": ("Learn from manual item picks", "یادگیری از انتخاب دستی کالا"),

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
    "collect_title": ("Data collection", "جمع‌آوری داده"),
    "collect_idle": ("Put a pastry in the box. When the weight settles, choose what it was.",
                     "شیرینی را در جعبه بگذارید. وقتی وزن ثابت شد، نوعش را انتخاب کنید."),
    "collect_pending": ("Added {grams:.0f} g - which pastry was it?",
                        "{grams:.0f} گرم اضافه شد — کدام شیرینی بود؟"),
    "collect_search": ("Search", "جستجو"),
    "collect_save": ("Save", "ثبت"),
    "collect_skip": ("Skip", "رد کردن"),
    "collect_status": ("saved {saved}  ·  uploaded {sent}  ·  waiting to upload {queued}  ·  skipped {skipped}",
                       "ثبت‌شده {saved}  ·  ارسال‌شده {sent}  ·  در صف ارسال {queued}  ·  ردشده {skipped}"),
    "collect_saved": ("Saved: {name}", "ثبت شد: {name}"),
    "sell_title": ("Sale by addition", "فروش با افزودن"),
    "sell_idle": ("Put an item in the box. When the weight settles, its name is suggested.",
                  "کالا را در جعبه بگذارید. وقتی وزن ثابت شد، نامش پیشنهاد می‌شود."),
    "sell_thinking": ("Added {grams:.0f} g - recognising...", "{grams:.0f} گرم اضافه شد — در حال تشخیص..."),
    "sell_pending": ("Added {grams:.0f} g - choose:", "{grams:.0f} گرم اضافه شد — انتخاب کنید:"),
    "sell_added": ("Added to the invoice: {name} {grams:.0f} g", "به فاکتور اضافه شد: {name} {grams:.0f} گرم"),
    "sell_auto": ("Added automatically: {name} {grams:.0f} g - wrong? choose the right one",
                  "خودکار اضافه شد: {name} {grams:.0f} گرم — اشتباه است؟ درستش را انتخاب کنید"),
    "sell_changed": ("Changed to {name}", "تغییر کرد به {name}"),
    "sell_no_model": ("The model is still loading - choose from the list", "مدل هنوز آماده نیست — از فهرست انتخاب کنید"),
    "tray_overexposed": ("The tray is too bright for the camera: {percent:.0f}% of it is pure white, "
                         "so it cannot see anything change there. Turn on 'Lock exposure' in Settings > "
                         "Camera and capture again: the exposure is then fitted to the tray by itself. "
                         "If it is already on, reduce the light over the tray.",
                         "سینی برای دوربین بیش از حد روشن است: {percent:.0f}٪ آن سفیدِ کامل است و "
                         "دوربین هیچ تغییری را آنجا نمی‌بیند. در تنظیمات > دوربین «قفل نوردهی» را روشن کنید "
                         "و دوباره ثبت کنید: نوردهی خودکار با سینی تنظیم می‌شود. اگر روشن است، نور بالای "
                         "سینی را کم کنید."),
    "fitting_exposure": ("Fitting the camera's exposure to the tray...", "تنظیم نوردهی دوربین با سینی..."),
    "exposure_fitted": ("Exposure set to {value:g} for this tray", "نوردهی روی {value:g} تنظیم شد"),
    "tray_settling": ("Waiting for the view to be still - take your hands away from the tray",
                      "در انتظار ثابت شدن تصویر — دست‌ها را از روی سینی بردارید"),
    "tray_settle_timeout": ("The view never settled, so the empty tray was captured anyway. If "
                            "detection misbehaves, make sure nothing is moving in front of the "
                            "camera and capture it again.",
                            "تصویر ثابت نشد و سینی خالی به‌هرحال ثبت شد. اگر تشخیص درست کار نکرد، "
                            "مطمئن شوید چیزی جلوی دوربین حرکت نمی‌کند و دوباره ثبت کنید."),
    "tray_unstable": ("This view is not steady enough to detect anything reliably "
                      "(noise {median:.0f}, {percent:.0f}% of the tray). The usual cause is a shiny or "
                      "curved surface whose reflections move, or a camera that keeps changing its own "
                      "exposure. Put a flat matte sheet over the tray area, tape it down so it cannot "
                      "shift, keep the light steady, and capture again.",
                      "این نما آن‌قدر ثابت نیست که تشخیص قابل اعتماد باشد "
                      "(نویز {median:.0f}، {percent:.0f}٪ از سینی). علت معمولش سطح براق یا قوسی است که "
                      "بازتاب‌هایش جابه‌جا می‌شود، یا دوربینی که مدام نوردهی خودش را عوض می‌کند. یک "
                      "سطح صاف و مات روی ناحیه سینی بگذارید و بچسبانید که تکان نخورد، نور را ثابت "
                      "نگه دارید و دوباره ثبت کنید."),
    "tray_marginal": ("The empty tray was captured, but this view is only just steady enough "
                      "(noise {median:.0f}). Detection will be unreliable. A flat matte surface and "
                      "steady light would fix it.",
                      "سینی خالی ثبت شد، اما این نما به‌سختی به حد لازم می‌رسد (نویز {median:.0f}). "
                      "تشخیص قابل اتکا نخواهد بود. یک سطح صاف و مات با نور ثابت حلش می‌کند."),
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
    "apply_found": ("Use this scale", "استفاده از این ترازو"),
    "scale_via": ("via {source}", "از طریق {source}"),

    # ---- weight and the invoice ----
    "tray_weight": ("On the tray", "روی سینی"),
    "invoiced_weight": ("On the invoice", "در فاکتور"),
    "new_weight": ("New item", "کالای جدید"),
    "weighing_mode": ("Weighing", "روش توزین"),
    "mode_cumulative": ("Items stay on the tray (weigh the difference)", "کالاها روی سینی می\u200cمانند (اختلاف وزن)"),
    "mode_replace": ("Tray is emptied between items", "سینی بین کالاها خالی می\u200cشود"),
    "weight_mismatch": ("The tray holds {diff} more than the invoice", "سینی {diff} بیشتر از فاکتور است"),
    "weight_missing": ("The tray holds {diff} less than the invoice", "سینی {diff} کمتر از فاکتور است"),
    "weight_matches": ("Tray matches the invoice", "وزن سینی با فاکتور مطابقت دارد"),
    "checkout_mismatch": ("The tray does not match the invoice ({diff}). Check the items before finishing.",
                          "وزن سینی با فاکتور مطابقت ندارد ({diff}). قبل از پایان، کالاها را بررسی کنید."),
    "checkout_anyway": ("Finish anyway", "به هر حال پایان بده"),
    "nothing_new": ("Nothing new on the tray", "کالای جدیدی روی سینی نیست"),
    "weight_tolerance": ("Allowed difference (kg)", "اختلاف مجاز (کیلوگرم)"),
    "block_mismatch": ("Block checkout when the tray does not match", "جلوگیری از تسویه وقتی وزن مطابقت ندارد"),

    # ---- similar items ----
    "did_you_mean": ("Or is it:", "یا شاید:"),
    "ambiguous": ("Two items look alike here. Please choose.", "دو کالا اینجا شبیه هم هستند. لطفاً انتخاب کنید."),
    "chosen": ("Chosen: {name}", "انتخاب\u200cشده: {name}"),
    "candidates_label": ("Alternatives", "گزینه\u200cهای دیگر"),
    "is_it": ("Is it {name}? Tap to confirm.", "آیا {name} است؟ برای تأیید بزنید."),
    "confirm_needed": ("Not sure - choose the item below", "مطمئن نیستم - کالا را از پایین انتخاب کنید"),

    # ---- performance ----
    "fast_inference": ("Optimize the model for this CPU (recommended)", "بهینه\u200cسازی مدل برای این پردازنده (توصیه می\u200cشود)"),
    "optimizing_model": ("Optimizing the model for this CPU...", "در حال بهینه\u200cسازی مدل برای این پردازنده..."),
    "optimized_ready": ("Model optimized: recognition is now about three times faster",
                        "مدل بهینه شد: تشخیص حدود سه برابر سریع\u200cتر شد"),

    "save_diagnostics": ("Save diagnostics", "ذخیره اطلاعات عیب‌یابی"),
    "diagnostics_saved": ("Diagnostic file saved: {path}", "فایل عیب‌یابی ذخیره شد: {path}"),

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
