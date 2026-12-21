"""Modul perspective transform dan peningkatan kualitas."""
import cv2
import numpy as np

def four_point_transform(img, corners):
    """Luruskan perspektif dokumen dari 4 sudut terurut."""
    tl, tr, br, bl = corners
    width = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    height = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    width, height = max(width, 1), max(height, 1)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(corners.astype("float32"), dst)
    return cv2.warpPerspective(img, M, (width, height))

def normalize_orientation(img):
    """Putar 90 derajat bila hasil lebih lebar daripada tinggi (dokumen dibuat potret)."""
    h, w = img.shape[:2]
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE) if w > h else img

def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

def koreksi_pencahayaan(gray):
    """Bagi gambar dengan perkiraan latar kertas agar pencahayaan merata."""
    h, w = gray.shape
    k = max(15, (w // 40) | 1)
    bg = cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), max(5, w / 30))
    return cv2.divide(gray, bg, scale=255)

def sharpen(gray, amount=0.8, sigma=1.5):
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    return cv2.addWeighted(gray, 1 + amount, blur, -amount, 0)

def thr_global(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, out = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out

def thr_adaptive(gray, C=10):
    block = max(11, int(gray.shape[1] / 25) | 1)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, C)

def tingkatkan(warp_bgr):
    """Semua varian peningkatan kualitas dari hasil perspective transform."""
    g = to_gray(warp_bgr)
    perjelas = sharpen(koreksi_pencahayaan(g))
    return {"grayscale": g, "koreksi_sharpen": perjelas, "global": thr_global(g), "adaptive": thr_adaptive(g)}
