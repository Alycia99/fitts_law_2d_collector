import csv
import ctypes
import math
import os
import random
import time
import tkinter as tk
from datetime import datetime
from tkinter import messagebox, ttk

# Windows'ta yüksek DPI ekranlarda bulanıklığı ve koordinat kaymasını önler
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass


# --- DENEY SABİTLERİ ---
MOVE_THRESHOLD_PX = 5.0          # RT -> MT geçiş hareket eşiği (piksel)
FOREPERIOD_MIN_MS = 400          # Rastgele bekleme alt sınırı (ms)
FOREPERIOD_MAX_MS = 1000         # Rastgele bekleme üst sınırı (ms)
START_BTN_RADIUS = 22            # BAŞLA butonunun yarıçapı (piksel)
SCREEN_MARGIN = 45               # Ekran kenar boşluğu (piksel)
ACCOT_ZHAI_ETA_REF = 1.0 / 7.3   # Referans fare yön katsayısı (Accot & Zhai, 2003)

# 1:1, 2:1, 3:1, 1:2 ve 1:3 oranlarını kapsayan dikdörtgen buton havuzu (W, H)
BUTTON_SHAPES = [
    (32, 32), (48, 48), (64, 64),   # 1:1 (Kare)
    (64, 32), (96, 48),             # 2:1 (Yatay)
    (72, 24), (96, 32),             # 3:1 (Yatay)
    (32, 64), (48, 96),             # 1:2 (Dikey)
    (24, 72), (32, 96),             # 1:3 (Dikey)
]


def compute_directional_extents(w: float, h: float, angle_rad: float):
    """
    Yaklaşım açısı boyunca hedef genişliğini (W') ve
    harekete dik hedef yüksekliğini (H_perp) hesaplar.
    """
    c = abs(math.cos(angle_rad))
    s = abs(math.sin(angle_rad))

    w_along = h if c < 1e-9 else (w if s < 1e-9 else min(w / c, h / s))
    h_perp = w if c < 1e-9 else (h if s < 1e-9 else min(w / s, h / c))
    return w_along, h_perp


class Fitts2DCollectorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("2B Ayrık Buton Erişim Süresi Veri Toplayıcı")
        self.root.configure(bg="#1E1E2E")

        # Deney durum değişkenleri
        self.state = "SETUP"  # SETUP | WAIT_START | FOREPERIOD | TARGET_ACTIVE | DONE
        self.participant_id = ""
        self.device_type = "mouse"
        self.total_main_trials = 100
        self.total_practice_trials = 5

        self.trial_queue = []
        self.current_trial_idx = 0
        self.current_trial = None

        # Zamanlama ve koordinat kayıtları
        self.start_click_x = 0.0
        self.start_click_y = 0.0
        self.foreperiod_ms = 0
        self.target_appear_t = 0.0
        self.move_start_t = None
        self.after_job = None

        # CSV ve oturum istatistikleri
        self.csv_path = ""
        self.main_rts = []
        self.main_mts = []
        self.main_errors = 0
        self.main_completed = 0

        self.build_setup_ui()

    # ------------------------------------------------------------------
    # 1. KURULUM EKRANI
    # ------------------------------------------------------------------
    def build_setup_ui(self):
        self.setup_frame = tk.Frame(self.root, bg="#1E1E2E", padx=36, pady=28)
        self.setup_frame.pack(expand=True)

        tk.Label(
            self.setup_frame,
            text="2B Ayrık Buton Veri Toplama Deneyi",
            font=("Segoe UI", 16, "bold"),
            fg="#CDD6F4",
            bg="#1E1E2E",
        ).grid(row=0, column=0, columnspan=2, pady=(0, 18))

        # Katılımcı ID
        tk.Label(
            self.setup_frame, text="Katılımcı ID:", font=("Segoe UI", 11),
            fg="#BAC2DE", bg="#1E1E2E", anchor="w"
        ).grid(row=1, column=0, sticky="w", pady=6)
        self.entry_pid = tk.Entry(self.setup_frame, font=("Segoe UI", 11), width=20)
        self.entry_pid.insert(0, "P01")
        self.entry_pid.grid(row=1, column=1, pady=6, padx=(12, 0))

        # Cihaz Türü
        tk.Label(
            self.setup_frame, text="Giriş Cihazı:", font=("Segoe UI", 11),
            fg="#BAC2DE", bg="#1E1E2E", anchor="w"
        ).grid(row=2, column=0, sticky="w", pady=6)
        self.combo_device = ttk.Combobox(
            self.setup_frame, values=["mouse", "touchpad"], state="readonly",
            font=("Segoe UI", 11), width=18
        )
        self.combo_device.current(0)
        self.combo_device.grid(row=2, column=1, pady=6, padx=(12, 0))

        # Alıştırma Denemesi Sayısı
        tk.Label(
            self.setup_frame, text="Alıştırma Denemesi:", font=("Segoe UI", 11),
            fg="#BAC2DE", bg="#1E1E2E", anchor="w"
        ).grid(row=3, column=0, sticky="w", pady=6)
        self.entry_practice = tk.Entry(self.setup_frame, font=("Segoe UI", 11), width=20)
        self.entry_practice.insert(0, "5")
        self.entry_practice.grid(row=3, column=1, pady=6, padx=(12, 0))

        # Ana Deneme Sayısı
        tk.Label(
            self.setup_frame, text="Ana Deneme Sayısı:", font=("Segoe UI", 11),
            fg="#BAC2DE", bg="#1E1E2E", anchor="w"
        ).grid(row=4, column=0, sticky="w", pady=6)
        self.entry_trials = tk.Entry(self.setup_frame, font=("Segoe UI", 11), width=20)
        self.entry_trials.insert(0, "100")
        self.entry_trials.grid(row=4, column=1, pady=6, padx=(12, 0))

        info_text = (
            "Talimat: Mavi BAŞLA dairesine tıklayıp bekleyin.\n"
            "Yeşil dikdörtgen hedef göründüğünde mümkün olduğunca hızlı ve isabetli tıklayın.\n"
            "Hedef belirmeden imleci oynatırsanız deneme tekrarlanır. Çıkmak için ESC."
        )
        tk.Label(
            self.setup_frame, text=info_text, font=("Segoe UI", 9),
            fg="#A6ADC8", bg="#1E1E2E", justify="left"
        ).grid(row=5, column=0, columnspan=2, pady=(16, 18))

        tk.Button(
            self.setup_frame,
            text="Tam Ekran Başlat",
            font=("Segoe UI", 11, "bold"),
            bg="#89B4FA",
            fg="#11111B",
            activebackground="#74C7EC",
            padx=20,
            pady=8,
            relief="flat",
            cursor="hand2",
            command=self.start_experiment,
        ).grid(row=6, column=0, columnspan=2)

    # ------------------------------------------------------------------
    # 2. DENEY BAŞLATMA VE KOŞUL ÜRETİMİ
    # ------------------------------------------------------------------
    def start_experiment(self):
        pid = self.entry_pid.get().strip()
        if not pid:
            messagebox.showwarning("Eksik Bilgi", "Lütfen bir Katılımcı ID girin.")
            return

        try:
            practice_n = int(self.entry_practice.get().strip())
            main_n = int(self.entry_trials.get().strip())
            if practice_n < 0 or main_n <= 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Geçersiz Sayı", "Deneme sayıları geçerli pozitif tam sayı olmalıdır.")
            return

        self.participant_id = pid
        self.device_type = self.combo_device.get()
        self.total_practice_trials = practice_n
        self.total_main_trials = main_n

        # Kurulum ekranını kapatıp tam ekran tuvale geç
        self.setup_frame.destroy()
        self.root.attributes("-fullscreen", True)
        self.root.update_idletasks()

        self.screen_w = self.root.winfo_width()
        self.screen_h = self.root.winfo_height()

        self.canvas = tk.Canvas(
            self.root,
            width=self.screen_w,
            height=self.screen_h,
            bg="#181825",
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True)

        self.canvas.bind("<Motion>", self.on_mouse_move)
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.root.bind("<Escape>", self.abort_experiment)

        self.init_csv_file()
        self.trial_queue = self.generate_trials(practice_n, main_n)
        self.current_trial_idx = 0
        self.show_start_button()

    def init_csv_file(self):
        os.makedirs("data", exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(
            "data", f"fitts2d_{self.participant_id}_{self.device_type}_{ts}.csv"
        )
        self.csv_headers = [
            "trial_no", "is_practice", "participant_id", "device_type",
            "screen_w", "screen_h",
            "start_x", "start_y", "target_x", "target_y",
            "target_w", "target_h", "click_x", "click_y",
            "distance_D", "angle_deg", "w_along", "h_perp",
            "id_smaller_of", "id_w_prime", "id_accot_zhai",
            "foreperiod_ms", "rt_ms", "mt_ms", "total_time_ms",
            "is_error", "timestamp",
        ]
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(self.csv_headers)

    def generate_trials(self, practice_n: int, main_n: int):
        """
        Ekranın tüm bölgelerini (merkez, kenar, köşe), 150-700 px mesafe bandını
        ve farklı en-boy oranlarını dengeli örnekleyen deneme listesi üretir.
        """
        max_possible_d = min(700, int(math.hypot(self.screen_w, self.screen_h) * 0.55))
        min_d = min(150, max_possible_d - 60)

        # Mesafe bantları: kısa, orta, uzun
        band1_end = min_d + (max_possible_d - min_d) / 3.0
        band2_end = min_d + 2.0 * (max_possible_d - min_d) / 3.0
        distance_bands = [
            (min_d, band1_end),
            (band1_end, band2_end),
            (band2_end, max_possible_d),
        ]

        def create_one_trial(is_practice: int, shape_idx: int, band_idx: int):
            w, h = BUTTON_SHAPES[shape_idx % len(BUTTON_SHAPES)]
            d_low, d_high = distance_bands[band_idx % len(distance_bands)]

            pad_x = max(SCREEN_MARGIN, w // 2 + 12)
            pad_y = max(SCREEN_MARGIN, h // 2 + 12)
            start_pad = SCREEN_MARGIN + START_BTN_RADIUS

            for _ in range(150):
                sx = random.uniform(start_pad, self.screen_w - start_pad)
                sy = random.uniform(start_pad, self.screen_h - start_pad)
                dist = random.uniform(d_low, d_high)
                angle = random.uniform(0, 2 * math.pi)

                tx = sx + dist * math.cos(angle)
                ty = sy + dist * math.sin(angle)

                if pad_x <= tx <= (self.screen_w - pad_x) and pad_y <= ty <= (self.screen_h - pad_y):
                    return {
                        "is_practice": is_practice,
                        "start_x": round(sx, 1),
                        "start_y": round(sy, 1),
                        "target_x": round(tx, 1),
                        "target_y": round(ty, 1),
                        "target_w": w,
                        "target_h": h,
                    }

            # Çok küçük ekranlar için güvenli yedek konum
            sx, sy = self.screen_w * 0.3, self.screen_h * 0.5
            tx, ty = self.screen_w * 0.7, self.screen_h * 0.5
            return {
                "is_practice": is_practice,
                "start_x": round(sx, 1),
                "start_y": round(sy, 1),
                "target_x": round(tx, 1),
                "target_y": round(ty, 1),
                "target_w": w,
                "target_h": h,
            }

        practice_list = [
            create_one_trial(1, i, i) for i in range(practice_n)
        ]
        main_list = [
            create_one_trial(0, i, i // len(BUTTON_SHAPES)) for i in range(main_n)
        ]
        random.shuffle(practice_list)
        random.shuffle(main_list)
        return practice_list + main_list

    # ------------------------------------------------------------------
    # 3. DENEME AKIŞI (BAŞLA -> BEKLEME -> HEDEF -> KAYIT)
    # ------------------------------------------------------------------
    def draw_hud(self, status_msg: str = "", msg_color: str = "#A6ADC8"):
        t = self.current_trial
        if t["is_practice"]:
            phase = f"ALIŞTIRMA ({self.current_trial_idx + 1} / {self.total_practice_trials})"
        else:
            main_idx = self.current_trial_idx - self.total_practice_trials + 1
            phase = f"DENEME {main_idx} / {self.total_main_trials}"

        self.canvas.create_text(
            24, 20, anchor="nw",
            text=f"{phase}  |  Cihaz: {self.device_type}  |  Çıkış: ESC",
            fill="#6C7086", font=("Segoe UI", 10)
        )
        if status_msg:
            self.canvas.create_text(
                self.screen_w / 2, 24, anchor="n",
                text=status_msg, fill=msg_color, font=("Segoe UI", 12, "bold")
            )

    def show_start_button(self, warning_msg: str = ""):
        if self.current_trial_idx >= len(self.trial_queue):
            self.finish_experiment()
            return

        self.current_trial = self.trial_queue[self.current_trial_idx]
        self.state = "WAIT_START"
        self.move_start_t = None

        self.canvas.delete("all")
        self.draw_hud(warning_msg, "#F38BA8" if warning_msg else "#A6ADC8")

        sx, sy = self.current_trial["start_x"], self.current_trial["start_y"]
        r = START_BTN_RADIUS
        self.canvas.create_oval(
            sx - r, sy - r, sx + r, sy + r,
            fill="#89B4FA", outline="#CDD6F4", width=2, tags="start_btn"
        )
        self.canvas.create_text(
            sx, sy, text="BAŞLA", fill="#11111B",
            font=("Segoe UI", 8, "bold"), tags="start_btn"
        )

    def begin_foreperiod(self, click_x: float, click_y: float):
        self.state = "FOREPERIOD"
        self.start_click_x = float(click_x)
        self.start_click_y = float(click_y)
        self.foreperiod_ms = random.randint(FOREPERIOD_MIN_MS, FOREPERIOD_MAX_MS)

        self.canvas.delete("all")
        self.draw_hud("Bekleyin...", "#F9E2AF")

        # İmlecin beklemesi gereken küçük nokta
        sx, sy = self.start_click_x, self.start_click_y
        self.canvas.create_oval(
            sx - 5, sy - 5, sx + 5, sy + 5,
            fill="#F9E2AF", outline=""
        )

        self.after_job = self.root.after(self.foreperiod_ms, self.show_target)

    def show_target(self):
        self.after_job = None
        self.state = "TARGET_ACTIVE"
        self.move_start_t = None

        self.canvas.delete("all")
        self.draw_hud()

        t = self.current_trial
        tx, ty = t["target_x"], t["target_y"]
        hw, hh = t["target_w"] / 2.0, t["target_h"] / 2.0

        self.canvas.create_rectangle(
            tx - hw, ty - hh, tx + hw, ty + hh,
            fill="#A6E3A1", outline="#CDD6F4", width=2, tags="target_btn"
        )
        self.canvas.update_idletasks()
        self.target_appear_t = time.perf_counter()

    # ------------------------------------------------------------------
    # 4. FARE OLAYLARI
    # ------------------------------------------------------------------
    def on_mouse_move(self, event):
        if self.state == "FOREPERIOD":
            dist = math.hypot(event.x - self.start_click_x, event.y - self.start_click_y)
            if dist > MOVE_THRESHOLD_PX:
                if self.after_job is not None:
                    self.root.after_cancel(self.after_job)
                    self.after_job = None
                self.root.bell()
                self.show_start_button("Erken hareket! Hedef belirmeden imleci oynatmayın.")

        elif self.state == "TARGET_ACTIVE" and self.move_start_t is None:
            dist = math.hypot(event.x - self.start_click_x, event.y - self.start_click_y)
            if dist >= MOVE_THRESHOLD_PX:
                self.move_start_t = time.perf_counter()

    def on_mouse_down(self, event):
        if self.state == "WAIT_START":
            sx, sy = self.current_trial["start_x"], self.current_trial["start_y"]
            if math.hypot(event.x - sx, event.y - sy) <= START_BTN_RADIUS:
                self.begin_foreperiod(event.x, event.y)

        elif self.state == "TARGET_ACTIVE":
            click_t = time.perf_counter()
            self.record_trial(event.x, event.y, click_t)

    # ------------------------------------------------------------------
    # 5. METRİK HESAPLAMA VE CSV KAYDI
    # ------------------------------------------------------------------
    def record_trial(self, click_x: float, click_y: float, click_t: float):
        t = self.current_trial
        tx, ty = t["target_x"], t["target_y"]
        w, h = float(t["target_w"]), float(t["target_h"])

        # İsabet kontrolü
        hit = (tx - w / 2.0 <= click_x <= tx + w / 2.0) and (
            ty - h / 2.0 <= click_y <= ty + h / 2.0
        )
        is_error = 0 if hit else 1

        # Zamanlama (RT ve MT ayrımı)
        total_time_ms = (click_t - self.target_appear_t) * 1000.0
        if self.move_start_t is not None:
            rt_ms = (self.move_start_t - self.target_appear_t) * 1000.0
            mt_ms = (click_t - self.move_start_t) * 1000.0
        else:
            rt_ms = total_time_ms
            mt_ms = 0.0

        # Geometrik ve Fitts metrikleri
        dx = tx - self.start_click_x
        dy = ty - self.start_click_y
        distance_d = math.hypot(dx, dy)
        angle_rad = math.atan2(dy, dx)
        angle_deg = math.degrees(angle_rad)

        w_along, h_perp = compute_directional_extents(w, h, angle_rad)
        id_smaller_of = math.log2(distance_d / min(w, h) + 1.0)
        id_w_prime = math.log2(distance_d / w_along + 1.0)
        id_accot_zhai = math.log2(
            math.sqrt((distance_d / w_along) ** 2 + ACCOT_ZHAI_ETA_REF * (distance_d / h_perp) ** 2)
            + 1.0
        )

        row = [
            self.current_trial_idx + 1,
            t["is_practice"],
            self.participant_id,
            self.device_type,
            self.screen_w,
            self.screen_h,
            round(self.start_click_x, 2),
            round(self.start_click_y, 2),
            round(tx, 2),
            round(ty, 2),
            int(w),
            int(h),
            round(float(click_x), 2),
            round(float(click_y), 2),
            round(distance_d, 2),
            round(angle_deg, 2),
            round(w_along, 2),
            round(h_perp, 2),
            round(id_smaller_of, 4),
            round(id_w_prime, 4),
            round(id_accot_zhai, 4),
            self.foreperiod_ms,
            round(rt_ms, 2),
            round(mt_ms, 2),
            round(total_time_ms, 2),
            is_error,
            datetime.now().isoformat(timespec="milliseconds"),
        ]

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(row)

        if not t["is_practice"]:
            self.main_completed += 1
            self.main_errors += is_error
            if not is_error:
                self.main_rts.append(rt_ms)
                self.main_mts.append(mt_ms)

        self.current_trial_idx += 1

        if is_error:
            self.root.bell()
            self.show_start_button("Hedef ıskalandı (Hata kaydedildi).")
        else:
            self.show_start_button()

    # ------------------------------------------------------------------
    # 6. BİTİŞ VE ÖZET
    # ------------------------------------------------------------------
    def abort_experiment(self, _event=None):
        if self.after_job is not None:
            self.root.after_cancel(self.after_job)
        self.finish_experiment(aborted=True)

    def finish_experiment(self, aborted: bool = False):
        self.state = "DONE"
        self.canvas.delete("all")

        avg_rt = sum(self.main_rts) / len(self.main_rts) if self.main_rts else 0.0
        avg_mt = sum(self.main_mts) / len(self.main_mts) if self.main_mts else 0.0
        err_rate = (self.main_errors / self.main_completed * 100.0) if self.main_completed else 0.0

        title = "Deney Erken Sonlandırıldı" if aborted else "Deney Tamamlandı!"
        summary = (
            f"{title}\n\n"
            f"Tamamlanan Ana Deneme: {self.main_completed} / {self.total_main_trials}\n"
            f"Ortalama Reaksiyon Süresi (RT): {avg_rt:.1f} ms\n"
            f"Ortalama Erişim Süresi (MT): {avg_mt:.1f} ms\n"
            f"Hata Oranı (ER): %{err_rate:.2f}\n\n"
            f"Kayıt dosyası: {os.path.abspath(self.csv_path)}\n\n"
            f"Pencereyi kapatmak için herhangi bir tuşa basın."
        )
        self.canvas.create_text(
            self.screen_w / 2, self.screen_h / 2,
            text=summary, fill="#CDD6F4", font=("Segoe UI", 13), justify="center"
        )
        self.root.bind("<Key>", lambda _e: self.root.destroy())


if __name__ == "__main__":
    root = tk.Tk()
    app = Fitts2DCollectorApp(root)
    root.mainloop()
