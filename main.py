"""Document Scanner. Jalankan: python -m streamlit run main.py"""
import io
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from detection import draw_corners
from pipeline import deteksi, rasio_sisi, scan_dengan_sudut

MAKS_SISI = 2000
MODE = {
    "Diperjelas (disarankan)": "koreksi_sharpen",
    "Berwarna": "warna",
    "Grayscale": "grayscale",
    "Hitam-putih (global)": "global",
    "Hitam-putih (adaptif)": "adaptive",
}
S = st.session_state

st.set_page_config(page_title="Document Scanner", page_icon="📄", layout="wide")
st.title("📄 Document Scanner")
st.caption("Unggah foto dokumen, aplikasi akan meluruskan dan membersihkannya.")


def baca_foto(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is not None and max(img.shape[:2]) > MAKS_SISI:
        k = MAKS_SISI / max(img.shape[:2])
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return img


@st.cache_data(show_spinner="Mendeteksi dokumen...")
def deteksi_foto(data):
    return deteksi(baca_foto(data))


def siapkan_unduhan(gambar):
    """Ubah hasil scan jadi byte PNG, JPG, dan PDF (lebar halaman A4)."""
    rgb = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB) if gambar.ndim == 3 else gambar
    pil = Image.fromarray(rgb)
    hasil = {}
    for ekstensi, fmt, opsi in (("png", "PNG", {}), ("jpg", "JPEG", {"quality": 95})):
        buf = io.BytesIO()
        pil.save(buf, fmt, **opsi)
        hasil[ekstensi] = buf.getvalue()
    lebar_inci = 8.27 if pil.height >= pil.width else 11.69
    buf = io.BytesIO()
    pil.save(buf, "PDF", resolution=pil.width / lebar_inci)
    hasil["pdf"] = buf.getvalue()
    return hasil


def proses(img, corners):
    return {"scan": scan_dengan_sudut(img, corners)["scan"], "corners": corners.copy()}


file = st.file_uploader("Unggah foto dokumen", type=["jpg", "jpeg", "png"])
if file is None:
    st.info("Belum ada foto. Unggah foto dokumen (JPG atau PNG) untuk memulai.")
    st.stop()

data = file.getvalue()
img = baca_foto(data)
if img is None:
    st.error("Foto tidak bisa dibaca. Coba file lain.")
    st.stop()
h, w = img.shape[:2]
kunci = f"{file.name}-{file.size}"

if S.get("kunci") != kunci:  # foto baru: deteksi otomatis lalu scan pertama
    hasil = deteksi_foto(data)
    c = hasil["corners"]
    S.kunci = kunci
    S.tidak_terdeteksi = c is None
    S.terpotong = bool(hasil["terpotong"])
    S.auto = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], "float32") if c is None else np.asarray(c, "float32")
    S.corners = S.auto.copy()
    S.drag_id = None
    S.hasil = proses(img, S.corners)

st.sidebar.header("Pengaturan")
mode = st.sidebar.selectbox("Versi hasil scan", list(MODE))
if st.sidebar.button("🔍 Scan dokumen", type="primary"):
    with st.spinner("Memproses..."):
        S.hasil = proses(img, S.corners)
if st.sidebar.button("↩️ Reset titik"):
    S.corners = S.auto.copy()
st.sidebar.caption("Tarik titik biru di foto asli ke sudut kertas yang benar, lalu klik **Scan dokumen**.")

if S.tidak_terdeteksi:
    st.warning("Dokumen tidak terdeteksi otomatis. Tarik keempat titik ke sudut kertas, lalu klik Scan dokumen.")
elif rasio_sisi(S.corners) < 0.85:
    st.warning("Bentuk area tampak janggal. Periksa titik biru, tarik ke sudut kertas bila perlu.")
elif S.terpotong and np.allclose(S.corners, S.auto):
    st.warning("Ada sudut dokumen yang terpotong di foto. Periksa titik biru, atau tarik manual.")

kiri, kanan = st.columns(2)
with kiri:
    st.subheader("Foto asli")
    st.caption("Tekan di dekat titik biru, tarik ke sudut kertas, lalu lepas.")
    v = streamlit_image_coordinates(
        cv2.cvtColor(draw_corners(img, S.corners), cv2.COLOR_BGR2RGB),
        width="stretch", click_and_drag=True, cursor="crosshair", key=f"geser-{kunci}",
    )
if v and "x1" in v:
    eid = (v.get("unix_time"), v["x1"], v["y1"], v["x2"], v["y2"])
    if eid != S.drag_id:  # proses tiap gerakan sekali saja
        S.drag_id = eid
        sx, sy = w / v["width"], h / v["height"]
        awal = np.array([v["x1"] * sx, v["y1"] * sy])
        akhir = np.array([v["x2"] * sx, v["y2"] * sy])
        i = int(np.argmin(np.linalg.norm(S.corners - awal, axis=1)))  # titik terdekat
        S.corners[i] = np.clip(akhir, 0, [w - 1, h - 1])
        st.rerun()

with kanan:
    st.subheader("Hasil scan")
    berubah = not np.allclose(S.hasil["corners"], S.corners)
    if berubah:
        st.info("Titik sudah diubah. Klik **Scan dokumen** di panel kiri untuk memperbarui hasil.")
    gambar = S.hasil["scan"][MODE[mode]]
    unduh, nama = siapkan_unduhan(gambar), Path(file.name).stem
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ PNG", unduh["png"], f"scan_{nama}.png", "image/png", disabled=berubah)
    c2.download_button("⬇️ JPG", unduh["jpg"], f"scan_{nama}.jpg", "image/jpeg", disabled=berubah)
    c3.download_button("📄 PDF", unduh["pdf"], f"scan_{nama}.pdf", "application/pdf", disabled=berubah)
    st.image(gambar, channels="BGR" if gambar.ndim == 3 else "GRAY", caption=mode)
