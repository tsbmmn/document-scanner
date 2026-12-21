"""Tes cepat: python tes_modul.py foto.jpg"""
import sys

import cv2

from detection import detect_document, draw_corners
from enhancement import four_point_transform, normalize_orientation, tingkatkan

img = cv2.imread(sys.argv[1])
if img is None:
    sys.exit("Foto tidak bisa dibaca, cek nama/lokasi file.")

hasil = detect_document(img)
print("Metode:", hasil["metode"], "| terpotong:", hasil["terpotong"])
if hasil["corners"] is None:
    sys.exit("Dokumen tidak terdeteksi.")

warp = normalize_orientation(four_point_transform(img, hasil["corners"]))
cv2.imwrite("cek_sudut.jpg", draw_corners(img, hasil["corners"]))
cv2.imwrite("cek_scan.png", tingkatkan(warp)["koreksi_sharpen"])
print("Tersimpan: cek_sudut.jpg dan cek_scan.png")
