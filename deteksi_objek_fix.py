import traceback

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk


# ============================================================
# PENGATURAN
# ============================================================

MAX_WIDTH = 900
PHONE_DARK_THRESHOLD = 90    # piksel lebih gelap dari nilai ini dianggap bagian handphone
PHONE_MIN_AREA = 5000        # luas minimum (piksel) agar sebuah area dianggap handphone
RULER_CM_DEFAULT = 15.0      # panjang penggaris yang tercetak (angka 0 sampai 15)


# ============================================================
# RESIZE
# ============================================================

def resize_image(image):
    height, width = image.shape[:2]
    if width <= MAX_WIDTH:
        return image

    scale = MAX_WIDTH / width
    return cv2.resize(image, (int(width * scale), int(height * scale)))


# ============================================================
# KALIBRASI DARI PENGGARIS (klik manual)
# ============================================================

def ambil_dua_titik(image, judul):
    """
    Membuka jendela gambar. Pengguna klik dua titik, yaitu tanda angka 0
    dan tanda angka 15 pada penggaris.
    Mengembalikan list berisi dua titik (x, y), atau None jika dibatalkan.
    """
    titik = []
    tampilan = image.copy()

    def klik(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(titik) < 2:
            titik.append((x, y))
            cv2.circle(tampilan, (x, y), 4, (0, 0, 255), -1)
            if len(titik) == 2:
                cv2.line(tampilan, titik[0], titik[1], (0, 0, 255), 2)

    cv2.namedWindow(judul, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(judul, klik)

    while True:
        cv2.imshow(judul, tampilan)
        key = cv2.waitKey(20) & 0xFF

        if len(titik) == 2:
            cv2.imshow(judul, tampilan)
            cv2.waitKey(400)
            break

        if key == 27:  # ESC untuk batal
            cv2.destroyWindow(judul)
            return None

        try:
            if cv2.getWindowProperty(judul, cv2.WND_PROP_VISIBLE) < 1:
                return None
        except cv2.error:
            return None

    cv2.destroyWindow(judul)
    return titik


def hitung_cm_per_px(titik_awal, titik_akhir, panjang_cm):
    """
    cm_per_px = panjang_asli_cm / panjang_piksel
    """
    panjang_px = float(np.hypot(titik_akhir[0] - titik_awal[0],
                                titik_akhir[1] - titik_awal[1]))
    if panjang_px == 0:
        raise ValueError("Dua titik penggaris tidak boleh berada di tempat yang sama.")
    return panjang_cm / panjang_px, panjang_px


# ============================================================
# SEGMENTASI HANDPHONE (threshold + connected component)
# ============================================================

def cari_handphone(image):
    """
    Mencari handphone sebagai area gelap terbesar yang tidak menyentuh tepi gambar.

    Langkah:
    1. Ubah ke grayscale dan blur.
    2. Threshold: piksel lebih gelap dari PHONE_DARK_THRESHOLD jadi putih (255).
    3. Morfologi untuk membersihkan noise dan menutup celah kecil di layar.
    4. Beri label setiap area putih yang terhubung (connected component).
    5. Pilih area terbesar yang memenuhi syarat. Luasnya adalah jumlah piksel
       yang berlabel sama.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, mask = cv2.threshold(blur, PHONE_DARK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)

    jumlah, label_map, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    tinggi, lebar = mask.shape[:2]
    terpilih = None
    luas_terpilih = 0

    # Label 0 adalah latar belakang, jadi dimulai dari 1
    for label in range(1, jumlah):
        x, y, w, h, area = stats[label]

        if area < PHONE_MIN_AREA:
            continue

        # Area yang menyentuh tepi gambar biasanya bayangan atau latar gelap
        if x == 0 or y == 0 or x + w >= lebar or y + h >= tinggi:
            continue

        if area > luas_terpilih:
            luas_terpilih = area
            terpilih = label

    if terpilih is None:
        return None

    # Mask khusus handphone: piksel yang labelnya sama dengan terpilih
    mask_hp = np.where(label_map == terpilih, 255, 0).astype(np.uint8)

    # Luas = jumlah piksel di mask
    area_px = int(np.count_nonzero(mask_hp))

    x, y, w, h, _ = stats[terpilih]
    cx, cy = centroids[terpilih]

    return {
        "mask": mask_hp,
        "area_px": area_px,
        "pusat": (int(cx), int(cy)),
        "bbox": (int(x), int(y), int(w), int(h)),
    }


# ============================================================
# HITUNG & GAMBAR LUAS
# ============================================================

def hitung_luas_hp(image, cm_per_px):
    """
    luas_cm2 = luas_px * (cm_per_px)^2
    """
    phone = cari_handphone(image)
    if phone is None:
        raise ValueError("Handphone tidak terdeteksi. Coba gambar dengan latar lebih terang.")

    luas_cm2 = phone["area_px"] * (cm_per_px ** 2)

    # Gambar hasil: area handphone diberi warna transparan
    result = image.copy()
    overlay = result.copy()
    overlay[phone["mask"] > 0] = (0, 255, 255)
    result = cv2.addWeighted(overlay, 0.35, result, 0.65, 0)

    x, y, w, h = phone["bbox"]
    cv2.rectangle(result, (x, y), (x + w, y + h), (255, 0, 255), 2)

    draw_text(result, f"HP: {luas_cm2:.2f} cm2",
              phone["pusat"][0] - 100, phone["pusat"][1], (0, 0, 0))

    ringkasan = (
        f"Skala: 1 px = {cm_per_px:.4f} cm\n"
        f"Luas handphone: {luas_cm2:.2f} cm²\n"
        f"(luas piksel: {phone['area_px']} px²)"
    )
    return result, ringkasan, luas_cm2


def draw_text(img, teks, x, y, warna=(0, 0, 0)):
    h, w = img.shape[:2]
    (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    x = min(max(int(x), 5), w - tw - 5)
    y = min(max(int(y), th + 5), h - 5)
    cv2.putText(img, teks, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, warna, 2)


# ============================================================
# GUI
# ============================================================

class Application:

    def __init__(self, root):
        self.root = root
        self.root.title("Luas Handphone dengan Penggaris")
        self.root.geometry("1150x780")

        self.image = None
        self.result = None
        self.cm_per_px = None

        tk.Label(
            root,
            text="Pengukuran Luas Handphone",
            font=("Arial", 18, "bold")
        ).pack(pady=10)

        tombol = tk.Frame(root)
        tombol.pack(pady=5)

        tk.Button(tombol, text="1. Pilih Gambar", command=self.choose_image,
                  width=18).grid(row=0, column=0, padx=5)
        tk.Button(tombol, text="2. Kalibrasi Penggaris", command=self.kalibrasi,
                  width=18).grid(row=0, column=1, padx=5)
        tk.Button(tombol, text="3. Hitung Luas HP", command=self.hitung,
                  width=18).grid(row=0, column=2, padx=5)
        tk.Button(tombol, text="Simpan Hasil", command=self.save_result,
                  width=18).grid(row=0, column=3, padx=5)

        panel = tk.LabelFrame(root, text="Pengaturan")
        panel.pack(pady=5)

        tk.Label(panel, text="Panjang penggaris (cm):").grid(row=0, column=0, padx=5, pady=3)
        self.entry_panjang = tk.Entry(panel, width=8)
        self.entry_panjang.insert(0, str(RULER_CM_DEFAULT))
        self.entry_panjang.grid(row=0, column=1, padx=5)

        tk.Label(
            panel,
            text=("Kalibrasi: klik tanda angka 0 lalu tanda angka 15 pada penggaris. "
                  "ESC untuk batal."),
            font=("Arial", 9), fg="gray"
        ).grid(row=1, column=0, columnspan=2, padx=5, pady=(0, 5))

        self.status = tk.Label(root, text="Pilih gambar terlebih dahulu.", font=("Arial", 11))
        self.status.pack(pady=5)

        frame_gambar = tk.Frame(root)
        frame_gambar.pack(fill="both", expand=True, padx=10, pady=10)

        frame_input = tk.LabelFrame(frame_gambar, text="Gambar Input")
        frame_input.pack(side="left", fill="both", expand=True, padx=5)

        frame_hasil = tk.LabelFrame(frame_gambar, text="Hasil")
        frame_hasil.pack(side="right", fill="both", expand=True, padx=5)

        self.input_label = tk.Label(frame_input, text="Belum ada gambar")
        self.input_label.pack(fill="both", expand=True)

        self.result_label = tk.Label(frame_hasil, text="Belum ada hasil")
        self.result_label.pack(fill="both", expand=True)

    def show_image(self, image, label):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        pil_image.thumbnail((500, 550))
        photo = ImageTk.PhotoImage(pil_image)
        label.configure(image=photo, text="")
        label.image = photo

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Pilih gambar",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")]
        )
        if not path:
            return

        image = cv2.imread(path)
        if image is None:
            messagebox.showerror("Error", "Gambar tidak dapat dibaca.")
            return

        self.image = resize_image(image)
        self.cm_per_px = None
        self.result = None
        self.show_image(self.image, self.input_label)
        self.result_label.configure(image="", text="Belum ada hasil")
        self.status.configure(text="Gambar dipilih. Lanjutkan dengan kalibrasi penggaris.")

    def kalibrasi(self):
        if self.image is None:
            messagebox.showwarning("Peringatan", "Pilih gambar terlebih dahulu.")
            return

        try:
            panjang_cm = float(self.entry_panjang.get().strip().replace(",", "."))
            if panjang_cm <= 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Input tidak valid", "Panjang penggaris harus angka lebih dari 0.")
            return

        titik = ambil_dua_titik(self.image, "Klik angka 0 dan angka 15 pada penggaris")
        if titik is None or len(titik) < 2:
            self.status.configure(text="Kalibrasi dibatalkan.")
            return

        try:
            self.cm_per_px, panjang_px = hitung_cm_per_px(titik[0], titik[1], panjang_cm)
        except ValueError as error:
            messagebox.showwarning("Input tidak valid", str(error))
            return

        self.status.configure(
            text=(f"Kalibrasi: penggaris {panjang_cm} cm = {panjang_px:.1f} px | "
                  f"1 px = {self.cm_per_px:.4f} cm")
        )

    def hitung(self):
        if self.image is None:
            messagebox.showwarning("Peringatan", "Pilih gambar terlebih dahulu.")
            return
        if self.cm_per_px is None:
            messagebox.showwarning("Peringatan", "Lakukan kalibrasi penggaris dulu (langkah 2).")
            return

        try:
            result, ringkasan, luas = hitung_luas_hp(self.image, self.cm_per_px)
            self.result = result
            self.show_image(result, self.result_label)
            self.status.configure(text=f"Luas handphone: {luas:.2f} cm²")
            messagebox.showinfo("Hasil Pengukuran", ringkasan)

        except ValueError as error:
            messagebox.showwarning("Perhatian", str(error))

        except Exception as error:
            traceback.print_exc()
            messagebox.showerror("Error", f"{type(error).__name__}: {error}")

    def save_result(self):
        if self.result is None:
            messagebox.showwarning("Peringatan", "Belum ada hasil.")
            return

        path = filedialog.asksaveasfilename(
            title="Simpan hasil",
            defaultextension=".jpg",
            filetypes=[("JPG", "*.jpg"), ("PNG", "*.png")]
        )
        if not path:
            return

        cv2.imwrite(path, self.result)
        messagebox.showinfo("Berhasil", "Hasil berhasil disimpan.")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    root = tk.Tk()
    app = Application(root)
    root.mainloop()