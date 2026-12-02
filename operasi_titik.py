from PIL import Image
import numpy as np
import math


# =====================================================
# 1. BACA CITRA & UBAH KE 8-BIT GRAYSCALE UKURAN 300x300
# =====================================================
def baca_citra(path):
    img = Image.open(path).convert('L')   # 'L' = grayscale 8 bit (0-255)
    img = img.resize((300, 300))          # paksa ukuran jadi 300x300
    array = np.array(img)                 # ubah ke array 2 dimensi (baris, kolom)
    return array


# =====================================================
# 2. INFORMASI DEPTH COLOR (KEDALAMAN WARNA)
# =====================================================
def info_depth_color(array):
    bit = 8
    level = 2 ** bit   # 2^8 = 256

    print("=== DEPTH COLOR ===")
    print(f"Bit depth   : {bit} bit")
    print(f"Jumlah level: {level} (rentang nilai 0 - {level - 1})")
    print()


# =====================================================
# 3. INFORMASI RESOLUSI CITRA
# =====================================================
def info_resolusi(array):
    tinggi, lebar = array.shape   # array.shape -> (jumlah baris, jumlah kolom)

    print("=== RESOLUSI ===")
    print(f"Lebar       : {lebar} px")
    print(f"Tinggi      : {tinggi} px")
    print(f"Total pixel : {lebar * tinggi} px")
    print()


# =====================================================
# 4. INFORMASI INTENSITAS WARNA
# =====================================================
def info_intensitas(array):
    print("=== INTENSITAS WARNA ===")
    print(f"Nilai minimum  : {array.min()}")
    print(f"Nilai maksimum : {array.max()}")
    print(f"Rata-rata      : {array.mean():.2f}")

    # Hitung histogram secara MANUAL (loop per pixel), bukan pakai fungsi siap pakai
    histogram = [0] * 256
    for baris in array:
        for pixel in baris:
            histogram[pixel] += 1

    print("Histogram (dikelompokkan per 32 level agar ringkas):")
    for i in range(0, 256, 32):
        jumlah = sum(histogram[i:i + 32])
        print(f"  Level {i:3d}-{i + 31:3d} : {jumlah} pixel")
    print()


# =====================================================
# 5. ROTASI CITRA MANUAL (TANPA LIBRARY ROTASI)
# =====================================================
def rotasi_manual(array, sudut_derajat):
    """
    Rumus rotasi titik (x, y) terhadap pusat (cx, cy) sejauh sudut theta:

        x' = (x - cx) * cos(theta) - (y - cy) * sin(theta) + cx
        y' = (x - cx) * sin(theta) + (y - cy) * cos(theta) + cy

    Di sini kita pakai INVERSE MAPPING: untuk setiap pixel HASIL (x, y),
    kita cari pixel itu berasal dari mana di citra ASLI.
    Cara ini dipakai supaya tidak ada 'lubang' (pixel kosong) pada hasil rotasi.
    """
    tinggi, lebar = array.shape
    sudut = math.radians(sudut_derajat)   # ubah derajat ke radian

    hasil = np.zeros((tinggi, lebar), dtype=np.uint8)  # siapkan kanvas kosong (hitam)

    pusat_x = lebar / 2
    pusat_y = tinggi / 2

    for y in range(tinggi):
        for x in range(lebar):
            # geser koordinat supaya pusat rotasi ada di (0,0)
            x_geser = x - pusat_x
            y_geser = y - pusat_y

            # rotasi BALIK (kebalikan arah) untuk mencari posisi asal pixel
            x_asal = x_geser * math.cos(sudut) + y_geser * math.sin(sudut) + pusat_x
            y_asal = -x_geser * math.sin(sudut) + y_geser * math.cos(sudut) + pusat_y

            x_asal = int(round(x_asal))
            y_asal = int(round(y_asal))

            # ambil nilai pixel jika koordinat asal masih di dalam citra
            if 0 <= x_asal < lebar and 0 <= y_asal < tinggi:
                hasil[y, x] = array[y_asal, x_asal]
            else:
                hasil[y, x] = 0   # di luar area citra -> jadikan hitam

    return hasil


# =====================================================
# PROGRAM UTAMA
# =====================================================
if __name__ == "__main__":
    path_gambar = "gambar.jpg"   # <-- ganti sesuai nama file gambar kamu
    sudut_rotasi = 90            # <-- ganti sesuai kebutuhan (misal 30, 90, -45, dst)

    citra = baca_citra(path_gambar)

    info_depth_color(citra)
    info_resolusi(citra)
    info_intensitas(citra)

    citra_rotasi = rotasi_manual(citra, sudut_rotasi)

    Image.fromarray(citra).save("citra_asli2.jpg")
    Image.fromarray(citra_rotasi).save("citra_rotasi2.jpg")

    print(f"Rotasi sebesar {sudut_rotasi} derajat selesai.")
    print("Cek file: citra_asli2.jpg dan citra_rotasi2.jpg")
