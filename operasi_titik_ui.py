"""
TUGAS VISI KOMPUTER - OPERASI TITIK (VERSI UI SEDERHANA)
==========================================================
UI dibuat pakai Tkinter (bawaan Python, tidak perlu install tambahan).

Fitur:
1. Tombol "Buka Gambar"      -> input gambar dari komputer
2. Tombol "Depth Color"      -> tampilkan info bit depth (8 bit, 256 level)
3. Tombol "Resolusi"         -> tampilkan info lebar x tinggi
4. Tombol "Intensitas Warna" -> tampilkan min, max, rata-rata, histogram
5. Kotak input sudut + Tombol "Rotasi Manual" -> rotasi TANPA library rotate
   (rumus rotasi ditulis manual dengan loop, sama seperti versi sebelumnya)

Semua hasil (gambar asli, gambar hasil rotasi, dan teks info) ditampilkan
dalam satu jendela yang sama.

Cara jalankan:
    python operasi_titik_ui.py
"""

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import math


# =====================================================
# FUNGSI-FUNGSI OPERASI TITIK (SAMA SEPERTI VERSI SEBELUMNYA)
# =====================================================

def ke_grayscale_300(path):
    """Baca gambar, ubah ke grayscale 8-bit, resize 300x300."""
    img = Image.open(path).convert('L')
    img = img.resize((300, 300))
    return np.array(img)


def teks_depth_color():
    bit = 8
    level = 2 ** bit
    return f"=== DEPTH COLOR ===\nBit depth   : {bit} bit\nJumlah level: {level} (0 - {level - 1})\n"


def teks_resolusi(array):
    tinggi, lebar = array.shape
    return (f"=== RESOLUSI ===\nLebar       : {lebar} px\n"
            f"Tinggi      : {tinggi} px\nTotal pixel : {lebar * tinggi} px\n")


def teks_intensitas(array):
    histogram = [0] * 256
    for baris in array:
        for pixel in baris:
            histogram[pixel] += 1

    teks = "=== INTENSITAS WARNA ===\n"
    teks += f"Nilai minimum  : {array.min()}\n"
    teks += f"Nilai maksimum : {array.max()}\n"
    teks += f"Rata-rata      : {array.mean():.2f}\n"
    teks += "Histogram (per 32 level):\n"
    for i in range(0, 256, 32):
        jumlah = sum(histogram[i:i + 32])
        teks += f"  Level {i:3d}-{i + 31:3d} : {jumlah} pixel\n"
    return teks


def rotasi_manual(array, sudut_derajat):
    """Rotasi manual pakai rumus matriks rotasi + inverse mapping (tanpa library rotate)."""
    tinggi, lebar = array.shape
    sudut = math.radians(sudut_derajat)
    hasil = np.zeros((tinggi, lebar), dtype=np.uint8)

    pusat_x = lebar / 2
    pusat_y = tinggi / 2

    for y in range(tinggi):
        for x in range(lebar):
            x_geser = x - pusat_x
            y_geser = y - pusat_y

            x_asal = x_geser * math.cos(sudut) + y_geser * math.sin(sudut) + pusat_x
            y_asal = -x_geser * math.sin(sudut) + y_geser * math.cos(sudut) + pusat_y

            x_asal = int(round(x_asal))
            y_asal = int(round(y_asal))

            if 0 <= x_asal < lebar and 0 <= y_asal < tinggi:
                hasil[y, x] = array[y_asal, x_asal]
            else:
                hasil[y, x] = 0

    return hasil


# =====================================================
# APLIKASI UI (TKINTER)
# =====================================================
class AplikasiOperasiTitik:
    def __init__(self, root):
        self.root = root
        self.root.title("Operasi Titik - Visi Komputer")
        self.root.geometry("760x560")

        self.citra_array = None      # array gambar grayscale 300x300 (asli)
        self.citra_tk_asli = None    # untuk ditampilkan di Tkinter (harus disimpan referensinya)
        self.citra_tk_hasil = None

        # ---------- BAGIAN ATAS: MENU / TOMBOL ----------
        frame_menu = tk.Frame(root, pady=10)
        frame_menu.pack(side=tk.TOP, fill=tk.X)

        tk.Button(frame_menu, text="1. Buka Gambar", width=16,
                  command=self.buka_gambar).grid(row=0, column=0, padx=5)

        tk.Button(frame_menu, text="2. Depth Color", width=16,
                  command=self.tampil_depth_color).grid(row=0, column=1, padx=5)

        tk.Button(frame_menu, text="3. Resolusi", width=16,
                  command=self.tampil_resolusi).grid(row=0, column=2, padx=5)

        tk.Button(frame_menu, text="4. Intensitas Warna", width=16,
                  command=self.tampil_intensitas).grid(row=0, column=3, padx=5)

        tk.Label(frame_menu, text="Sudut (°):").grid(row=1, column=0, pady=8)
        self.input_sudut = tk.Entry(frame_menu, width=8)
        self.input_sudut.insert(0, "45")
        self.input_sudut.grid(row=1, column=1, sticky="w")

        tk.Button(frame_menu, text="5. Rotasi Manual", width=16,
                  command=self.tampil_rotasi).grid(row=1, column=2, padx=5)

        # ---------- BAGIAN TENGAH: TAMPILAN GAMBAR (ASLI & HASIL) ----------
        frame_gambar = tk.Frame(root)
        frame_gambar.pack(side=tk.TOP, pady=10)

        frame_asli = tk.LabelFrame(frame_gambar, text="Citra Asli (300x300, 8-bit)")
        frame_asli.grid(row=0, column=0, padx=10)
        self.label_asli = tk.Label(frame_asli, text="(belum ada gambar)", width=38, height=18)
        self.label_asli.pack()

        frame_hasil = tk.LabelFrame(frame_gambar, text="Hasil Rotasi")
        frame_hasil.grid(row=0, column=1, padx=10)
        self.label_hasil = tk.Label(frame_hasil, text="(belum ada hasil)", width=38, height=18)
        self.label_hasil.pack()

        # ---------- BAGIAN BAWAH: KOTAK TEKS UNTUK INFO ----------
        frame_info = tk.LabelFrame(root, text="Informasi / Output")
        frame_info.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.kotak_teks = tk.Text(frame_info, height=10, font=("Consolas", 10))
        self.kotak_teks.pack(fill=tk.BOTH, expand=True)

    # -------------------------------------------------
    # FUNGSI-FUNGSI TOMBOL
    # -------------------------------------------------
    def buka_gambar(self):
        path = filedialog.askopenfilename(
            filetypes=[("Gambar", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not path:
            return

        self.citra_array = ke_grayscale_300(path)

        img_tampil = Image.fromarray(self.citra_array).resize((250, 250))
        self.citra_tk_asli = ImageTk.PhotoImage(img_tampil)
        self.label_asli.config(image=self.citra_tk_asli, text="")

        # kosongkan hasil rotasi sebelumnya
        self.label_hasil.config(image="", text="(belum ada hasil)")

        self.kotak_teks.delete("1.0", tk.END)
        self.kotak_teks.insert(tk.END, "Gambar berhasil dimuat dan diubah ke 300x300 grayscale.\n")

    def cek_gambar_ada(self):
        if self.citra_array is None:
            messagebox.showwarning("Peringatan", "Buka gambar terlebih dahulu!")
            return False
        return True

    def tampil_depth_color(self):
        if not self.cek_gambar_ada():
            return
        self.kotak_teks.delete("1.0", tk.END)
        self.kotak_teks.insert(tk.END, teks_depth_color())

    def tampil_resolusi(self):
        if not self.cek_gambar_ada():
            return
        self.kotak_teks.delete("1.0", tk.END)
        self.kotak_teks.insert(tk.END, teks_resolusi(self.citra_array))

    def tampil_intensitas(self):
        if not self.cek_gambar_ada():
            return
        self.kotak_teks.delete("1.0", tk.END)
        self.kotak_teks.insert(tk.END, teks_intensitas(self.citra_array))

    def tampil_rotasi(self):
        if not self.cek_gambar_ada():
            return
        try:
            sudut = float(self.input_sudut.get())
        except ValueError:
            messagebox.showerror("Error", "Sudut harus berupa angka!")
            return

        hasil = rotasi_manual(self.citra_array, sudut)

        img_tampil = Image.fromarray(hasil).resize((250, 250))
        self.citra_tk_hasil = ImageTk.PhotoImage(img_tampil)
        self.label_hasil.config(image=self.citra_tk_hasil, text="")

        self.kotak_teks.delete("1.0", tk.END)
        self.kotak_teks.insert(tk.END, f"Rotasi manual sebesar {sudut} derajat berhasil ditampilkan.\n")
        self.kotak_teks.insert(tk.END, "(Dihitung dengan rumus matriks rotasi + loop manual, tanpa library rotate)\n")


# =====================================================
# JALANKAN APLIKASI
# =====================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = AplikasiOperasiTitik(root)
    root.mainloop()
