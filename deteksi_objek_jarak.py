import math
import os
import traceback

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk


# ============================================================
# PENGATURAN
# ============================================================

# None = pakai ukuran asli gambar. Isi angka (misalnya 900) jika ingin diperkecil.
MAX_WIDTH = None

# Parameter Hough di bawah ini disetel untuk lebar gambar ACUAN_LEBAR.
# Untuk gambar yang lebih lebar, parameter itu diskalakan otomatis.
ACUAN_LEBAR = 900

# Garis (Hough Line)
LINE_THRESHOLD = 100
LINE_MIN_LENGTH = 100
LINE_MAX_GAP = 10
MAX_LINES = 8

# Lingkaran (Hough Circle)
CIRCLE_MIN_RADIUS = 45
CIRCLE_MAX_RADIUS = 80
CIRCLE_MIN_DISTANCE = 80
CIRCLE_PARAM1 = 100
CIRCLE_PARAM2 = 70
CIRCLE_MIN_SUPPORT = 0.35
MAX_CIRCLES = 5

# Handphone (4 sisi dari Hough Line)
HP_MIN_LINE_FRAC = 0.05       # panjang minimum garis = 5% sisi terpendek gambar
HP_HOUGH_THRESHOLD = 50
HP_MAX_GARIS = 30
HP_DARK_VALUE = 90
HP_MIN_DARK_RATIO = 0.6
HP_MIN_ASPEK = 1.3
HP_MAX_ASPEK = 3.5

# Warna (BGR)
WARNA_GARIS = (0, 0, 255)
WARNA_LINGKARAN = (0, 255, 0)
WARNA_HP = (255, 0, 255)
WARNA_TEKS = (0, 0, 0)
WARNA_SUDUT = (0, 0, 255)
WARNA_SISI_HP = [(255, 255, 0), (0, 255, 255), (0, 255, 0), (255, 0, 0)]

PANJANG_PENGGARIS_CM = 15.0
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ============================================================
# BACA / SIMPAN GAMBAR
# ============================================================

def baca_gambar(path):
    """cv2.imread versi aman untuk path non-ASCII di Windows."""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def simpan_gambar(path, image):
    """cv2.imwrite versi aman untuk path non-ASCII di Windows."""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buffer = cv2.imencode(ext, image)
    if ok:
        buffer.tofile(path)
    return ok


def resize_image(image):
    """Jika MAX_WIDTH None, gambar tidak diubah sama sekali."""
    if MAX_WIDTH is None:
        return image
    height, width = image.shape[:2]
    if width <= MAX_WIDTH:
        return image
    scale = MAX_WIDTH / width
    return cv2.resize(image, (int(width * scale), int(height * scale)))


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess(image):
    """Grayscale, blur, lalu Canny sebagai peta tepi untuk Hough."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1)
    edges = cv2.Canny(blur, 60, 150)
    return gray, edges


# ============================================================
# HOUGH LINE TRANSFORM
# ============================================================

def detect_lines(edges, f):
    """
    Hough Line Transform (probabilistik).
    Rumus dasar: rho = x cos(theta) + y sin(theta)
    f = faktor skala terhadap ACUAN_LEBAR.
    """
    mentah = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=LINE_THRESHOLD,
        minLineLength=int(LINE_MIN_LENGTH * f),
        maxLineGap=max(1, int(round(LINE_MAX_GAP * f)))
    )
    if mentah is None:
        return []

    garis = mentah.reshape(-1, 4).astype(float)
    panjang = np.hypot(garis[:, 2] - garis[:, 0], garis[:, 3] - garis[:, 1])
    urut = np.argsort(-panjang)[:MAX_LINES]
    return [tuple(int(v) for v in garis[i]) for i in urut]


def draw_lines(result, lines):
    for x1, y1, x2, y2 in lines:
        cv2.line(result, (x1, y1), (x2, y2), WARNA_GARIS, 3)
    return len(lines)


# ============================================================
# HOUGH CIRCLE TRANSFORM
# ============================================================

def detect_circles(gray, edges, f):
    """
    Hough Circle Transform.
    Persamaan lingkaran: (x - a)^2 + (y - b)^2 = r^2
    Hasil diverifikasi: keliling harus berimpit dengan tepi.
    """
    mentah = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=int(CIRCLE_MIN_DISTANCE * f),
        param1=CIRCLE_PARAM1,
        param2=CIRCLE_PARAM2,
        minRadius=int(CIRCLE_MIN_RADIUS * f),
        maxRadius=int(CIRCLE_MAX_RADIUS * f)
    )
    if mentah is None:
        return []

    tinggi, lebar = edges.shape[:2]
    k = max(3, int(5 * f))
    tepi_tebal = cv2.dilate(edges, np.ones((k, k), np.uint8))
    sudut = np.linspace(0, 2 * np.pi, 360, endpoint=False)

    valid = []
    for x, y, r in np.round(np.asarray(mentah).reshape(-1, 3)).astype(int):
        px = np.clip((x + r * np.cos(sudut)).astype(int), 0, lebar - 1)
        py = np.clip((y + r * np.sin(sudut)).astype(int), 0, tinggi - 1)
        skor = np.mean(tepi_tebal[py, px] > 0)
        if skor >= CIRCLE_MIN_SUPPORT:
            valid.append((int(x), int(y), int(r)))

    return valid[:MAX_CIRCLES]


def draw_circles(result, circles):
    for i, (x, y, r) in enumerate(circles, start=1):
        cv2.circle(result, (x, y), r, WARNA_LINGKARAN, 3)
        cv2.circle(result, (x, y), 4, WARNA_LINGKARAN, -1)
        draw_text(result, f"C{i}", x - 12, y - r - 8, (0, 128, 0))
    return len(circles)


# ============================================================
# HANDPHONE DARI 4 SISI HOUGH LINE
# ============================================================

def _beda_sudut(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def _garis_abc(x1, y1, x2, y2):
    """Persamaan garis ax + by + c = 0 dari dua titik."""
    return y1 - y2, x2 - x1, x1 * y2 - x2 * y1


def _titik_potong(l1, l2):
    """Titik potong dua garis (aturan Cramer). None jika sejajar."""
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-9:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return float(x), float(y)


def _cembung(q):
    tanda = []
    for t in range(4):
        a, b, c = q[t], q[(t + 1) % 4], q[(t + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        tanda.append(np.sign(cross))
    return all(s >= 0 for s in tanda) or all(s <= 0 for s in tanda)


def luas_poligon(titik):
    """Luas poligon dari koordinat titik (rumus shoelace)."""
    x = titik[:, 0]
    y = titik[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def deteksi_hp_hough(gray, edges, f):
    """
    Mencari handphone sebagai persegi panjang dari 4 sisi Hough Line.

    Urutan sudut:
        P1 = garis i x garis k
        P2 = garis i x garis l
        P3 = garis j x garis l
        P4 = garis j x garis k
    Sehingga:
        L1 = P1-P2 (garis i), L2 = P3-P4 (garis j),
        L3 = P4-P1 (garis k), L4 = P2-P3 (garis l)
    """
    tinggi, lebar = edges.shape[:2]
    sisi_pendek = min(tinggi, lebar)

    mentah = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=HP_HOUGH_THRESHOLD,
        minLineLength=int(HP_MIN_LINE_FRAC * sisi_pendek),
        maxLineGap=max(1, int(round(8 * f)))
    )
    if mentah is None:
        return None

    garis = mentah.reshape(-1, 4).astype(float)
    panjang = np.hypot(garis[:, 2] - garis[:, 0], garis[:, 3] - garis[:, 1])
    garis = garis[np.argsort(-panjang)[:HP_MAX_GARIS]]
    n = len(garis)

    sudut = [np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180 for x1, y1, x2, y2 in garis]
    abc = [_garis_abc(*g) for g in garis]

    d_min = HP_MIN_LINE_FRAC * sisi_pendek
    d_maks = 0.6 * max(tinggi, lebar)
    luas_maks = 0.5 * tinggi * lebar
    luas_min = 1000 * f * f

    sejajar = []
    for i in range(n):
        for j in range(i + 1, n):
            if _beda_sudut(sudut[i], sudut[j]) > 8:
                continue
            a, b, c = abc[i]
            mx = (garis[j][0] + garis[j][2]) / 2
            my = (garis[j][1] + garis[j][3]) / 2
            jarak = abs(a * mx + b * my + c) / max(math.hypot(a, b), 1e-9)
            if d_min <= jarak <= d_maks:
                sejajar.append((i, j))

    terbaik = None
    luas_terbaik = 0.0

    for (i, j) in sejajar:
        for (k, l) in sejajar:
            if len({i, j, k, l}) < 4:
                continue
            if _beda_sudut(sudut[i], sudut[k]) < 75:
                continue

            p1 = _titik_potong(abc[i], abc[k])
            p2 = _titik_potong(abc[i], abc[l])
            p3 = _titik_potong(abc[j], abc[l])
            p4 = _titik_potong(abc[j], abc[k])
            if None in (p1, p2, p3, p4):
                continue

            sudut_kotak = np.array([p1, p2, p3, p4], dtype=float)
            if np.any(sudut_kotak[:, 0] < 0) or np.any(sudut_kotak[:, 0] >= lebar):
                continue
            if np.any(sudut_kotak[:, 1] < 0) or np.any(sudut_kotak[:, 1] >= tinggi):
                continue
            if not _cembung(sudut_kotak):
                continue

            luas = luas_poligon(sudut_kotak)
            if luas < luas_min or luas > luas_maks or luas <= luas_terbaik:
                continue

            s = [np.hypot(*(sudut_kotak[t] - sudut_kotak[(t + 1) % 4])) for t in range(4)]
            sisi_a = (s[0] + s[2]) / 2
            sisi_b = (s[1] + s[3]) / 2
            aspek = max(sisi_a, sisi_b) / max(min(sisi_a, sisi_b), 1e-9)
            if not (HP_MIN_ASPEK <= aspek <= HP_MAX_ASPEK):
                continue

            mask = np.zeros((tinggi, lebar), np.uint8)
            cv2.fillPoly(mask, [np.round(sudut_kotak).astype(np.int32)], 255)
            if np.mean(gray[mask > 0] < HP_DARK_VALUE) < HP_MIN_DARK_RATIO:
                continue

            luas_terbaik = luas
            terbaik = {
                "sudut": sudut_kotak,
                "area_px": float(luas),
                "pusat": (float(sudut_kotak[:, 0].mean()), float(sudut_kotak[:, 1].mean())),
                "sisi_px": (float(max(sisi_a, sisi_b)), float(min(sisi_a, sisi_b))),
                "garis_dipakai": [tuple(garis[i]), tuple(garis[j]),
                                  tuple(garis[k]), tuple(garis[l])],
            }

    return terbaik


# ============================================================
# SISI, PANJANG, DAN KOORDINAT
# ============================================================

PASANGAN_SISI = [(0, 1), (2, 3), (3, 0), (1, 2)]   # L1, L2, L3, L4


def hitung_sisi_hp(hp):
    """Panjang setiap sisi handphone (px) untuk L1 sampai L4."""
    sudut = hp["sudut"]
    return [(a, b, float(np.linalg.norm(sudut[b] - sudut[a]))) for a, b in PASANGAN_SISI]


def format_panjang(px, cm_per_px):
    if cm_per_px is None:
        return f"{px:.1f} px"
    return f"{px * cm_per_px:.2f} cm"


def format_luas(area_px, cm_per_px):
    if cm_per_px is None:
        return f"HP: {area_px:.0f} px2"
    return f"HP: {area_px * cm_per_px ** 2:.2f} cm2"


def cetak_koordinat_garis_hp(hp, cm_per_px, lebar_proses):
    if hp is None:
        return

    print(f"\nKoordinat sudut handphone (px, lebar gambar {lebar_proses} px):")
    for t, (x, y) in enumerate(hp["sudut"], start=1):
        print(f"  P{t}: ({x:.1f}, {y:.1f})")

    print("\nPanjang sisi handphone:")
    for idx, (a, b, panjang) in enumerate(hitung_sisi_hp(hp)):
        print(f"  L{idx + 1} (P{a + 1} -> P{b + 1}): {format_panjang(panjang, cm_per_px)}")

    print("\nSegmen Hough yang dipakai (ujung garis asli):")
    for idx, (x1, y1, x2, y2) in enumerate(hp["garis_dipakai"]):
        panjang_segmen = math.hypot(x2 - x1, y2 - y1)
        print(f"  L{idx + 1}: ({int(x1)}, {int(y1)}) -> ({int(x2)}, {int(y2)}) "
              f"| panjang segmen {format_panjang(panjang_segmen, cm_per_px)}")


# ============================================================
# GAMBAR HANDPHONE, SUDUT, DAN LABEL
# ============================================================

def _pt(p):
    return int(round(p[0])), int(round(p[1]))


def _tulis_teks_tengah(img, teks, x, y, warna):
    (tw, th), _ = cv2.getTextSize(teks, FONT, 0.5, 2)
    tinggi, lebar = img.shape[:2]
    x0 = int(min(max(x - tw / 2, 4), lebar - tw - 4))
    y0 = int(min(max(y + th / 2, th + 4), tinggi - 4))
    cv2.putText(img, teks, (x0, y0), FONT, 0.5, warna, 2, cv2.LINE_AA)


def gambar_hp(result, hp, cm_per_px):
    """Kotak handphone, titik P1 sampai P4 beserta koordinatnya, dan luas."""
    if hp is None:
        return

    cv2.polylines(result, [np.round(hp["sudut"]).astype(np.int32)], True, WARNA_HP, 3)

    cx, cy = hp["pusat"]
    for idx, (x, y) in enumerate(hp["sudut"]):
        cv2.circle(result, _pt((x, y)), 6, WARNA_SUDUT, -1)

        dx, dy = x - cx, y - cy
        norm = max(math.hypot(dx, dy), 1e-9)
        tx = x + dx / norm * 26
        ty = y + dy / norm * 26
        _tulis_teks_tengah(result, f"P{idx + 1}({x:.0f},{y:.0f})", tx, ty, WARNA_SUDUT)

    cv2.putText(result, format_luas(hp["area_px"], cm_per_px),
                (int(cx) - 70, int(cy)), FONT, 0.6, WARNA_TEKS, 2, cv2.LINE_AA)


def gambar_label_sisi_hp(result, hp, cm_per_px):
    """Setiap sisi (L1 sampai L4) digambar dengan warna sendiri dan diberi label panjang."""
    if hp is None:
        return

    cx, cy = hp["pusat"]
    for idx, (a, b, panjang) in enumerate(hitung_sisi_hp(hp)):
        pa, pb = hp["sudut"][a], hp["sudut"][b]
        warna = WARNA_SISI_HP[idx]
        cv2.line(result, _pt(pa), _pt(pb), warna, 3)

        mx = (pa[0] + pb[0]) / 2
        my = (pa[1] + pb[1]) / 2
        dx, dy = mx - cx, my - cy
        norm = max(math.hypot(dx, dy), 1e-9)
        tx = mx + dx / norm * 30
        ty = my + dy / norm * 30
        _tulis_teks_tengah(result, f"L{idx + 1}: {format_panjang(panjang, cm_per_px)}", tx, ty, warna)


# ============================================================
# KALIBRASI DARI PENGGARIS (klik manual)
# ============================================================

def ambil_dua_titik(image, judul):
    """Klik dua titik: tanda angka 0 dan angka 15. ESC untuk batal."""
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
            cv2.waitKey(500)
            break
        if key == 27:
            break
        try:
            if cv2.getWindowProperty(judul, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

    cv2.destroyWindow(judul)
    return titik if len(titik) == 2 else None


def hitung_cm_per_px(titik_awal, titik_akhir, panjang_cm):
    """cm_per_px = panjang_asli_cm / panjang_piksel"""
    panjang_px = math.hypot(titik_akhir[0] - titik_awal[0], titik_akhir[1] - titik_awal[1])
    if panjang_px == 0:
        raise ValueError("Dua titik penggaris tidak boleh berada di tempat yang sama.")
    return panjang_cm / panjang_px, panjang_px


# ============================================================
# TEKS UMUM
# ============================================================

def draw_text(img, teks, x, y, warna=(0, 0, 0)):
    h, w = img.shape[:2]
    (tw, th), _ = cv2.getTextSize(teks, FONT, 0.6, 2)
    x = min(max(int(x), 5), w - tw - 5)
    y = min(max(int(y), th + 5), h - 5)
    cv2.putText(img, teks, (x, y), FONT, 0.6, warna, 2, cv2.LINE_AA)


# ============================================================
# PROSES UTAMA
# ============================================================

def process_image(image, cm_per_px=None):
    f = image.shape[1] / ACUAN_LEBAR      # faktor skala parameter Hough
    gray, edges = preprocess(image)

    lines = detect_lines(edges, f)
    circles = detect_circles(gray, edges, f)
    hp = deteksi_hp_hough(gray, edges, f)

    luas_cm2 = hp["area_px"] * cm_per_px ** 2 if (hp is not None and cm_per_px) else None

    return {
        "lines": lines,
        "circles": circles,
        "hp": hp,
        "cm_per_px": cm_per_px,
        "luas_cm2": luas_cm2,
        "lebar": image.shape[1],
    }


def gambar_hasil(image, data):
    result = image.copy()
    draw_lines(result, data["lines"])
    draw_circles(result, data["circles"])
    gambar_hp(result, data["hp"], data["cm_per_px"])
    gambar_label_sisi_hp(result, data["hp"], data["cm_per_px"])
    return result


def buat_ringkasan(data):
    baris = [f"Ukuran gambar: {data['lebar']} px | Garis: {len(data['lines'])} | "
             f"Lingkaran: {len(data['circles'])}"]

    if data["cm_per_px"] is None:
        baris.append("Kalibrasi: belum dilakukan (hasil dalam piksel)")
    else:
        baris.append(f"Skala: 1 px = {data['cm_per_px']:.5f} cm")

    if data["hp"] is None:
        baris.append("Handphone: tidak terdeteksi")
        return "\n".join(baris)

    hp = data["hp"]
    c = data["cm_per_px"]
    p, l = hp["sisi_px"]
    if c is None:
        baris.append(f"Sisi handphone: {p:.0f} x {l:.0f} px")
        baris.append(f"Luas handphone: {hp['area_px']:.0f} px2")
    else:
        baris.append(f"Sisi handphone: {p * c:.2f} x {l * c:.2f} cm")
        baris.append(f"Luas handphone: {data['luas_cm2']:.2f} cm2")
        baris.append(f"(luas piksel: {hp['area_px']:.0f} px2)")

    baris.append("")
    baris.append("Koordinat sudut (px):")
    for t, (x, y) in enumerate(hp["sudut"], start=1):
        baris.append(f"  P{t}: ({x:.0f}, {y:.0f})")

    baris.append("Panjang sisi:")
    for idx, (a, b, panjang) in enumerate(hitung_sisi_hp(hp)):
        baris.append(f"  L{idx + 1} (P{a + 1}-P{b + 1}): {format_panjang(panjang, c)}")

    return "\n".join(baris)


# ============================================================
# GUI
# ============================================================

class PanelGambar(tk.Canvas):
    """Canvas yang menampilkan gambar menyesuaikan ukuran panel (data tetap ukuran asli)."""

    def __init__(self, parent, teks_kosong, **kwargs):
        super().__init__(parent, highlightthickness=0, bg=parent.cget("bg"), **kwargs)
        self.teks_kosong = teks_kosong
        self.gambar = None
        self._photo = None
        self.bind("<Configure>", lambda event: self._gambar_ulang())

    def tampilkan(self, image):
        self.gambar = image
        self._gambar_ulang()

    def kosongkan(self, teks):
        self.gambar = None
        self.teks_kosong = teks
        self._gambar_ulang()

    def _gambar_ulang(self):
        self.delete("all")
        lebar, tinggi = self.winfo_width(), self.winfo_height()
        if lebar < 10 or tinggi < 10:
            return
        if self.gambar is None:
            self.create_text(lebar // 2, tinggi // 2, text=self.teks_kosong)
            return

        pil_image = Image.fromarray(cv2.cvtColor(self.gambar, cv2.COLOR_BGR2RGB))
        skala = min(lebar / pil_image.width, tinggi / pil_image.height, 1.0)
        ukuran = (max(1, int(pil_image.width * skala)), max(1, int(pil_image.height * skala)))
        if ukuran != pil_image.size:
            pil_image = pil_image.resize(ukuran, Image.LANCZOS)

        self._photo = ImageTk.PhotoImage(pil_image)
        self.create_image(lebar // 2, tinggi // 2, image=self._photo)


class Application:

    def __init__(self, root):
        self.root = root
        self.root.title("Luas Handphone dengan Hough Transform")
        self.root.geometry("1150x800")

        self.image = None
        self.result = None
        self.data = None
        self.cm_per_px = None

        tk.Label(root, text="Pengukuran Luas Handphone (Hough Transform)",
                 font=("Arial", 18, "bold")).pack(pady=10)

        tombol = tk.Frame(root)
        tombol.pack(pady=5)
        tk.Button(tombol, text="1. Pilih Gambar", command=self.choose_image,
                  width=18).grid(row=0, column=0, padx=5)
        tk.Button(tombol, text="2. Kalibrasi Penggaris", command=self.kalibrasi,
                  width=18).grid(row=0, column=1, padx=5)
        tk.Button(tombol, text="3. Deteksi & Hitung", command=self.detect,
                  width=18).grid(row=0, column=2, padx=5)
        tk.Button(tombol, text="Simpan Hasil", command=self.save_result,
                  width=18).grid(row=0, column=3, padx=5)

        panel = tk.LabelFrame(root, text="Pengaturan")
        panel.pack(pady=5)
        tk.Label(panel, text="Panjang penggaris (cm):").grid(row=0, column=0, padx=5, pady=3)
        self.entry_panjang = tk.Entry(panel, width=8)
        self.entry_panjang.insert(0, str(PANJANG_PENGGARIS_CM))
        self.entry_panjang.grid(row=0, column=1, padx=5)
        tk.Label(panel,
                 text="Kalibrasi: klik tanda angka 0 lalu angka 15 pada penggaris. ESC untuk batal.",
                 font=("Arial", 9), fg="gray").grid(row=1, column=0, columnspan=2, padx=5, pady=(0, 5))

        self.status = tk.Label(root, text="Pilih gambar terlebih dahulu.", font=("Arial", 11))
        self.status.pack(pady=5)

        frame_gambar = tk.Frame(root)
        frame_gambar.pack(fill="both", expand=True, padx=10, pady=10)

        frame_input = tk.LabelFrame(frame_gambar, text="Gambar Input")
        frame_input.pack(side="left", fill="both", expand=True, padx=5)
        frame_hasil = tk.LabelFrame(frame_gambar, text="Hasil Deteksi")
        frame_hasil.pack(side="right", fill="both", expand=True, padx=5)

        self.input_panel = PanelGambar(frame_input, "Belum ada gambar", width=400, height=300)
        self.input_panel.pack(fill="both", expand=True)
        self.result_panel = PanelGambar(frame_hasil, "Belum ada hasil", width=400, height=300)
        self.result_panel.pack(fill="both", expand=True)

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Pilih gambar",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")]
        )
        if not path:
            return

        image = baca_gambar(path)
        if image is None:
            messagebox.showerror("Error", "Gambar tidak dapat dibaca.")
            return

        self.image = resize_image(image)
        self.result = None
        self.data = None
        self.cm_per_px = None
        self.input_panel.tampilkan(self.image)
        self.result_panel.kosongkan("Belum ada hasil")
        self.status.configure(
            text=f"Gambar dipilih ({self.image.shape[1]} x {self.image.shape[0]} px). "
                 f"Lanjutkan dengan kalibrasi penggaris."
        )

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
        if titik is None:
            self.status.configure(text="Kalibrasi dibatalkan.")
            return

        try:
            self.cm_per_px, panjang_px = hitung_cm_per_px(titik[0], titik[1], panjang_cm)
        except ValueError as error:
            messagebox.showwarning("Input tidak valid", str(error))
            return

        self.status.configure(
            text=f"Kalibrasi: {panjang_cm} cm = {panjang_px:.1f} px | 1 px = {self.cm_per_px:.5f} cm"
        )

    def detect(self):
        if self.image is None:
            messagebox.showwarning("Peringatan", "Pilih gambar terlebih dahulu.")
            return

        try:
            self.data = process_image(self.image, self.cm_per_px)
            self.result = gambar_hasil(self.image, self.data)
            self.result_panel.tampilkan(self.result)

            cetak_koordinat_garis_hp(self.data["hp"], self.cm_per_px, self.data["lebar"])

            ringkasan = buat_ringkasan(self.data)
            self.status.configure(text=ringkasan.split("\n")[0])
            print(ringkasan)
            messagebox.showinfo("Hasil Pengukuran", ringkasan)

        except Exception as error:
            traceback.print_exc()
            messagebox.showerror("Error", f"{type(error).__name__}: {error}")

    def save_result(self):
        if self.result is None:
            messagebox.showwarning("Peringatan", "Belum ada hasil deteksi.")
            return

        path = filedialog.asksaveasfilename(
            title="Simpan hasil deteksi",
            defaultextension=".jpg",
            filetypes=[("JPG", "*.jpg"), ("PNG", "*.png")]
        )
        if not path:
            return

        if not simpan_gambar(path, self.result):
            messagebox.showerror("Error", "Gambar hasil gagal disimpan.")
            return
        messagebox.showinfo("Berhasil", "Hasil deteksi berhasil disimpan.")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    root = tk.Tk()
    app = Application(root)
    root.mainloop()