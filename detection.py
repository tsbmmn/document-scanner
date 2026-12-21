"""Modul deteksi dokumen: preprocessing, Canny, kontur, GrabCut."""
import time

import cv2
import numpy as np

def resize_small(img, max_side):
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img, s

def order_points(pts):
    """Urutan: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah."""
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype="float32")

def preprocess(img, filter_type="gaussian", ksize=5):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if filter_type == "gaussian":
        return cv2.GaussianBlur(gray, (ksize, ksize), 0)
    if filter_type == "median":
        return cv2.medianBlur(gray, ksize)
    raise ValueError(f"filter_type tidak dikenal: {filter_type}")

def detect_edges(filtered, sigma=0.33):
    """Canny dengan ambang otomatis dari median intensitas, lalu closing."""
    med = float(np.median(filtered))
    low, high = int(max(0, (1 - sigma) * med)), int(min(255, (1 + sigma) * med))
    edges = cv2.Canny(filtered, low, high)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

def hull_to_quad(contour):
    """Kontur -> 4 titik (approxPolyDP pada convex hull, cadangan: persegi panjang berotasi)."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in np.arange(0.01, 0.09, 0.005):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return order_points(ap)
    return order_points(cv2.boxPoints(cv2.minAreaRect(hull)))

def detect_canny(img, filter_type="gaussian", ksize=5, max_side=1000, min_area_ratio=0.15):
    t0 = time.perf_counter()
    small, s = resize_small(img, max_side)
    edges = detect_edges(preprocess(small, filter_type, ksize))
    h, w = small.shape[:2]
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:10]
    corners = None
    for c in cnts:
        if cv2.contourArea(c) < min_area_ratio * h * w:
            break
        ap = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(ap) == 4 and cv2.isContourConvex(ap):
            corners = order_points(ap) / s
            break
    return {"corners": corners, "metode": "canny" if corners is not None else "canny-gagal",
            "edges": edges, "waktu_ms": (time.perf_counter() - t0) * 1000}

def detect_grabcut(img, max_side=500):
    t0 = time.perf_counter()
    small, s = resize_small(img, max_side)
    h, w = small.shape[:2]
    corners = None
    try:
        mask = np.zeros((h, w), np.uint8)
        bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
        rect = (int(w * 0.03), int(h * 0.03), int(w * 0.94), int(h * 0.94))
        cv2.grabCut(small, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        ks = max(7, int(min(h, w) * 0.025)) | 1
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)), iterations=2)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [c for c in cnts if cv2.contourArea(c) / (h * w) >= 0.12]
        if cnts:
            corners = hull_to_quad(max(cnts, key=cv2.contourArea)) / s
    except cv2.error:
        corners = None
    return {"corners": corners, "metode": "grabcut" if corners is not None else "gagal",
            "edges": None, "waktu_ms": (time.perf_counter() - t0) * 1000}

def sudut_terpotong(corners, shape, margin=0.045):
    """True jika ada sudut yang menempel atau sangat dekat tepi foto (<= 4,5%).
    Margin 4,5% dipakai karena GrabCut selalu menyisakan bingkai luar 3% sebagai latar."""
    h, w = shape[:2]
    x, y = corners[:, 0], corners[:, 1]
    return bool((x < margin * w).any() or (x > (1 - margin) * w).any() or (y < margin * h).any() or (y > (1 - margin) * h).any())

def detect_document(img, filter_type="gaussian", ksize=5):
    """Canny + kontur, cadangan GrabCut. Selalu mengembalikan dict yang sama."""
    t0 = time.perf_counter()
    res = detect_canny(img, filter_type, ksize)
    if res["corners"] is None:
        cad = detect_grabcut(img)
        cad["edges"] = res["edges"]
        res = cad
    res["terpotong"] = None if res["corners"] is None else sudut_terpotong(res["corners"], img.shape)
    res["waktu_ms"] = (time.perf_counter() - t0) * 1000
    return res

def draw_corners(img, corners, truth=None):
    v = img.copy()
    t = max(3, v.shape[1] // 200)
    if truth is not None:
        cv2.polylines(v, [truth.astype(np.int32)], True, (0, 0, 255), t)
    if corners is not None:
        cv2.polylines(v, [corners.astype(np.int32)], True, (0, 220, 0), t)
        for i, (x, y) in enumerate(corners):
            cv2.circle(v, (int(x), int(y)), t * 2, (255, 0, 0), -1)
            cv2.putText(v, str(i + 1), (int(x) + t * 3, int(y) - t * 3), cv2.FONT_HERSHEY_SIMPLEX, t / 2.0, (255, 0, 0), t)
    return v
