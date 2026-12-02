"""
TUGAS VISI KOMPUTER - PROJECT 2
OPERASI TITIK, GEOMETRI, DAN PENGOLAHAN CITRA LANJUTAN
=========================================================
Rumus-rumus yang dipakai diambil dari materi "Pengolahan Citra" (Idhawati Hestiningsih):

1. Brightness Modification : Ko = Ki + C
2. Contrast Enhancement    : Ko = G * (Ki - P) + P
3. Pencerminan (Flipping)  : horizontal / vertical / kombinasi
4. Rotasi Bebas (CCW)      : x' = x cos(theta) + y sin(theta)
                             y' = -x sin(theta) + y cos(theta)
                             w' = |w cos(theta)| + |h sin(theta)|
                             h' = |w sin(theta)| + |h cos(theta)|
5. Deteksi Tepi (Operator Robert) :
        K1(x,y) = f(x,y)   - f(x+1,y+1)     (diagonal 1)
        K2(x,y) = f(x,y+1) - f(x+1,y)       (diagonal 2)
        K0(x,y) = |K1(x,y)| + |K2(x,y)|
6. Noise Reduction         : operasi median 3x3

CATATAN PENTING:
- PIL & numpy HANYA dipakai untuk baca / tampilkan / simpan gambar (I/O), BUKAN untuk
  MEMPROSES citra. Semua operasi (kontras, brightness, pencerminan, rotasi, deteksi
  tepi, noise reduction) ditulis manual dengan perulangan (loop) sesuai rumus di atas.
  Tidak ada satupun fungsi cv2.*, PIL.ImageEnhance, PIL.ImageFilter, dsb yang dipakai
  untuk pemrosesan citra.

TAMPILAN (UI):
- Gambar ditampilkan dengan piksel yang terlihat jelas (di-zoom, tanpa smoothing).
  Gerakkan mouse di atas gambar untuk melihat koordinat (x, y) dan nilai intensitas
  piksel yang sedang ditunjuk (muncul di label status di atas gambar).
- Di bawah gambar terdapat 6 tombol operasi. Setiap tombol akan meminta parameter
  (jika perlu), memproses citra secara manual, lalu meminta kamu memilih lokasi &
  nama file untuk menyimpan HASILNYA sebagai FILE BARU.

Cara pakai:
    1. Ganti PATH_GAMBAR di bawah ini dengan nama file gambarmu
    2. Jalankan: python operasi_citra_2.py
"""

import math
import tkinter as tk
from tkinter import simpledialog, filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np


# =====================================================================
# GANTI NAMA / PATH FILE GAMBAR KAMU DI SINI
# =====================================================================
PATH_GAMBAR = "swiper2.jpg"

# Batas maksimum dimensi citra supaya loop manual (murni Python) tidak terlalu lambat
MAKS_DIMENSI = 300

# Faktor zoom saat menampilkan citra di canvas (supaya piksel terlihat jelas)
FAKTOR_ZOOM = 2


# =====================================================================
# BACA CITRA (I/O SAJA, BUKAN PEMROSESAN)
# =====================================================================
def baca_citra_grayscale(path):
    img = Image.open(path).convert('L')  # grayscale 8-bit (0-255)

    w, h = img.size
    if max(w, h) > MAKS_DIMENSI:
        skala = MAKS_DIMENSI / max(w, h)
        img = img.resize((int(w * skala), int(h * skala)))

    return np.array(img)


# =====================================================================
# 1. BRIGHTNESS MODIFICATION -> Ko = Ki + C
# =====================================================================
def brightness_manual(array, C):
    tinggi, lebar = array.shape
    hasil = np.zeros((tinggi, lebar), dtype=np.uint8)

    for y in range(tinggi):
        for x in range(lebar):
            nilai = int(array[y, x]) + C
            nilai = max(0, min(255, nilai))  # clipping ke rentang 0-255
            hasil[y, x] = nilai
    return hasil


# =====================================================================
# 2. CONTRAST ENHANCEMENT -> Ko = G (Ki - P) + P
# =====================================================================
def contrast_manual(array, G, P):
    tinggi, lebar = array.shape
    hasil = np.zeros((tinggi, lebar), dtype=np.uint8)

    for y in range(tinggi):
        for x in range(lebar):
            nilai = G * (int(array[y, x]) - P) + P
            nilai = int(round(nilai))
            nilai = max(0, min(255, nilai))
            hasil[y, x] = nilai
    return hasil


# =====================================================================
# 3. PENCERMINAN (FLIPPING)
#    Horizontal : x' = w - 1 - x , y' = y
#    Vertical   : y' = h - 1 - y , x' = x
#    Kombinasi  : x' = w - 1 - x , y' = h - 1 - y
# =====================================================================
def pencerminan_manual(array, mode):
    tinggi, lebar = array.shape
    hasil = np.zeros((tinggi, lebar), dtype=np.uint8)

    for y in range(tinggi):
        for x in range(lebar):
            if mode == "horizontal":
                x_baru = lebar - 1 - x
                y_baru = y
            elif mode == "vertical":
                x_baru = x
                y_baru = tinggi - 1 - y
            else:  # kombinasi
                x_baru = lebar - 1 - x
                y_baru = tinggi - 1 - y

            hasil[y_baru, x_baru] = array[y, x]
    return hasil


# =====================================================================
# 4. ROTASI BEBAS (CCW / berlawanan arah jarum jam)
#    x' = x cos(theta) + y sin(theta)
#    y' = -x sin(theta) + y cos(theta)
#    w' = |w cos(theta)| + |h sin(theta)|
#    h' = |w sin(theta)| + |h cos(theta)|
# =====================================================================
def rotasi_manual(array, sudut_derajat):
    tinggi, lebar = array.shape
    theta = math.radians(sudut_derajat)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    # ukuran citra hasil (bounding box) sesuai rumus di materi
    lebar_baru = max(1, int(round(abs(lebar * cos_t) + abs(tinggi * sin_t))))
    tinggi_baru = max(1, int(round(abs(lebar * sin_t) + abs(tinggi * cos_t))))

    # hitung 4 titik pojok citra asli setelah dirotasi, untuk mencari offset pergeseran
    # supaya semua koordinat hasil rotasi tidak ada yang negatif
    pojok = [(0, 0), (lebar - 1, 0), (0, tinggi - 1), (lebar - 1, tinggi - 1)]
    x_aksen_semua = [px * cos_t + py * sin_t for px, py in pojok]
    y_aksen_semua = [-px * sin_t + py * cos_t for px, py in pojok]
    x_min = min(x_aksen_semua)
    y_min = min(y_aksen_semua)

    hasil = np.zeros((tinggi_baru, lebar_baru), dtype=np.uint8)

    # INVERSE MAPPING: untuk tiap piksel pada citra HASIL, cari posisi asalnya
    # di citra INPUT (supaya tidak ada 'lubang' pada hasil rotasi)
    for Y in range(tinggi_baru):
        for X in range(lebar_baru):
            x_aksen = X + x_min
            y_aksen = Y + y_min

            # rotasi balik (invers) dari rumus rotasi CCW di atas
            x_asal = x_aksen * cos_t - y_aksen * sin_t
            y_asal = x_aksen * sin_t + y_aksen * cos_t

            x_asal = int(round(x_asal))
            y_asal = int(round(y_asal))

            if 0 <= x_asal < lebar and 0 <= y_asal < tinggi:
                hasil[Y, X] = array[y_asal, x_asal]
            else:
                hasil[Y, X] = 0  # di luar citra asli -> hitam

    return hasil


# =====================================================================
# 5. DETEKSI TEPI - OPERATOR ROBERT
#    K1(x,y) = f(x,y)   - f(x+1,y+1)     (diagonal 1)
#    K2(x,y) = f(x,y+1) - f(x+1,y)       (diagonal 2)
#    K0(x,y) = |K1(x,y)| + |K2(x,y)|
# =====================================================================
def deteksi_tepi_robert_manual(array):
    tinggi, lebar = array.shape
    hasil = np.zeros((tinggi, lebar), dtype=np.uint8)

    for y in range(tinggi - 1):       # -1 karena butuh tetangga (x+1, y+1)
        for x in range(lebar - 1):    # -1 karena butuh tetangga (x+1, y+1)
            k1 = int(array[y, x]) - int(array[y + 1, x + 1])
            k2 = int(array[y, x + 1]) - int(array[y + 1, x])

            nilai = abs(k1) + abs(k2)
            nilai = min(255, nilai)   # clipping
            hasil[y, x] = nilai
    return hasil


# =====================================================================
# 6. NOISE REDUCTION - OPERASI MEDIAN 3x3
# =====================================================================
def noise_reduction_median_manual(array):
    tinggi, lebar = array.shape
    hasil = np.zeros((tinggi, lebar), dtype=np.uint8)

    for y in range(tinggi):
        for x in range(lebar):
            tetangga = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy = y + dy
                    xx = x + dx
                    # kalau di luar batas citra, pakai piksel tepi terdekat (clamp)
                    yy = max(0, min(tinggi - 1, yy))
                    xx = max(0, min(lebar - 1, xx))
                    tetangga.append(int(array[yy, xx]))

            tetangga.sort()
            median = tetangga[len(tetangga) // 2]   # nilai tengah dari 9 data
            hasil[y, x] = median
    return hasil


# =====================================================================
# APLIKASI UI (TKINTER)
# =====================================================================
class AplikasiCitra:
    def __init__(self, root, array_asli):
        self.root = root
        self.root.title("Project 2 - Operasi Citra (Visi Komputer)")

        self.array_asli = array_asli
        self.zoom = FAKTOR_ZOOM
        tinggi, lebar = array_asli.shape

        # ---------- LABEL STATUS (koordinat & nilai piksel) ----------
        self.label_status = tk.Label(
            root,
            text="Gerakkan mouse di atas gambar untuk melihat koordinat & nilai piksel",
            font=("Consolas", 10)
        )
        self.label_status.pack(pady=6)

        # ---------- CANVAS UNTUK MENAMPILKAN CITRA (DI-ZOOM) ----------
        img_tampil = Image.fromarray(array_asli).resize(
            (lebar * self.zoom, tinggi * self.zoom), Image.NEAREST  # NEAREST = tanpa smoothing, piksel terlihat jelas
        )
        self.foto = ImageTk.PhotoImage(img_tampil)

        self.canvas = tk.Canvas(root, width=lebar * self.zoom, height=tinggi * self.zoom)
        self.canvas.pack()
        self.canvas.create_image(0, 0, anchor="nw", image=self.foto)
        self.canvas.bind("<Motion>", self.saat_mouse_bergerak)

        # ---------- TOMBOL-TOMBOL OPERASI ----------
        frame_tombol = tk.Frame(root, pady=12)
        frame_tombol.pack()

        daftar_tombol = [
            ("1. Contrast", self.jalankan_contrast),
            ("2. Brightness", self.jalankan_brightness),
            ("3. Pencerminan", self.jalankan_pencerminan),
            ("4. Rotasi", self.jalankan_rotasi),
            ("5. Deteksi Tepi (Robert)", self.jalankan_deteksi_tepi),
            ("6. Noise Reduction", self.jalankan_noise_reduction),
        ]

        for i, (teks, fungsi) in enumerate(daftar_tombol):
            tk.Button(frame_tombol, text=teks, width=22, command=fungsi).grid(
                row=i // 3, column=i % 3, padx=5, pady=5
            )

    # -------------------------------------------------------------
    def saat_mouse_bergerak(self, event):
        x = event.x // self.zoom
        y = event.y // self.zoom
        tinggi, lebar = self.array_asli.shape
        if 0 <= x < lebar and 0 <= y < tinggi:
            nilai = self.array_asli[y, x]
            self.label_status.config(text=f"Pixel (x={x}, y={y})   nilai intensitas = {nilai}")

    # -------------------------------------------------------------
    def simpan_hasil(self, array_hasil, nama_default):
        img_hasil = Image.fromarray(array_hasil)
        path_simpan = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            initialfile=nama_default,
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png"), ("Semua file", "*.*")]
        )
        if path_simpan:
            img_hasil.save(path_simpan)
            messagebox.showinfo("Selesai", f"Hasil berhasil disimpan sebagai:\n{path_simpan}")

    # -------------------------------------------------------------
    # TOMBOL 1: CONTRAST
    def jalankan_contrast(self):
        G = simpledialog.askfloat("Contrast", "Masukkan nilai G (koefisien penguatan kontras):", initialvalue=1.5)
        if G is None:
            return
        P = simpledialog.askfloat("Contrast", "Masukkan nilai P (pusat pengontrasan, 0-255):", initialvalue=128)
        if P is None:
            return

        hasil = contrast_manual(self.array_asli, G, P)
        self.simpan_hasil(hasil, "hasil_contrast.jpg")

    # TOMBOL 2: BRIGHTNESS
    def jalankan_brightness(self):
        C = simpledialog.askinteger("Brightness", "Masukkan nilai C (boleh negatif untuk menggelapkan):", initialvalue=30)
        if C is None:
            return

        hasil = brightness_manual(self.array_asli, C)
        self.simpan_hasil(hasil, "hasil_brightness.jpg")

    # TOMBOL 3: PENCERMINAN
    def jalankan_pencerminan(self):
        pilihan = simpledialog.askstring(
            "Pencerminan",
            "Ketik salah satu: horizontal / vertical / kombinasi"
        )
        if not pilihan:
            return
        pilihan = pilihan.strip().lower()
        if pilihan not in ("horizontal", "vertical", "kombinasi"):
            messagebox.showerror("Error", "Pilihan harus: horizontal, vertical, atau kombinasi")
            return

        hasil = pencerminan_manual(self.array_asli, pilihan)
        self.simpan_hasil(hasil, f"hasil_pencerminan_{pilihan}.jpg")

    # TOMBOL 4: ROTASI
    def jalankan_rotasi(self):
        sudut = simpledialog.askfloat("Rotasi", "Masukkan sudut rotasi (derajat, berlawanan arah jarum jam):", initialvalue=45)
        if sudut is None:
            return

        hasil = rotasi_manual(self.array_asli, sudut)
        self.simpan_hasil(hasil, "hasil_rotasi.jpg")

    # TOMBOL 5: DETEKSI TEPI (ROBERT)
    def jalankan_deteksi_tepi(self):
        hasil = deteksi_tepi_robert_manual(self.array_asli)
        self.simpan_hasil(hasil, "hasil_deteksi_tepi_robert.jpg")

    # TOMBOL 6: NOISE REDUCTION
    def jalankan_noise_reduction(self):
        hasil = noise_reduction_median_manual(self.array_asli)
        self.simpan_hasil(hasil, "hasil_noise_reduction.jpg")


# =====================================================================
# PROGRAM UTAMA
# =====================================================================
if __name__ == "__main__":
    citra = baca_citra_grayscale(PATH_GAMBAR)

    root = tk.Tk()
    app = AplikasiCitra(root, citra)
    root.mainloop()
