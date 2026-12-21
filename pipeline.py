"""Penghubung modul: deteksi (detection.py) -> luruskan + tingkatkan (enhancement.py)."""
import cv2
import numpy as np

from detection import detect_document, draw_corners
from enhancement import four_point_transform, normalize_orientation, tingkatkan


def rasio_sisi(c):
    """1.0 = sisi berhadapan sama panjang; makin kecil makin janggal."""
    s = [np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]
    return min(min(s[0], s[2]) / max(s[0], s[2]), min(s[1], s[3]) / max(s[1], s[3]))


def cerahkan(img):
    lut = (255 * (np.arange(256) / 255) ** 0.45).astype(np.uint8)
    return cv2.LUT(img, lut)


def deteksi(img):
    """Kalau bentuk hasil deteksi janggal, coba lagi pada foto yang dicerahkan."""
    hasil = detect_document(img)
    c = hasil["corners"]
    if c is None or rasio_sisi(c) < 0.85:
        ulang = detect_document(cerahkan(img))
        c2 = ulang["corners"]
        if c2 is not None and (c is None or rasio_sisi(c2) > rasio_sisi(c)):
            return ulang
    return hasil


def scan_dengan_sudut(img, corners):
    """Luruskan dokumen pada 4 sudut yang diberikan, lalu buat semua versi hasil."""
    corners = np.asarray(corners, dtype="float32")
    warp = normalize_orientation(four_point_transform(img, corners))
    return {"sudut": draw_corners(img, corners), "scan": {"warna": warp, **tingkatkan(warp)}}
