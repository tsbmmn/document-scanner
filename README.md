# Document Scanner (P01)

Aplikasi web untuk memindai foto dokumen: dokumen dideteksi, diluruskan, lalu kualitasnya ditingkatkan sehingga hasilnya mirip hasil scanner. Dibuat sebagai Final Project Computer Vision, topik **P01 – Automatic Document Scanner**.

**Demo online:**(https://document-scanner-comvis.streamlit.app/)

## Fitur

- Upload foto dokumen (JPG/PNG).
- Deteksi otomatis empat sudut dokumen.
- Koreksi sudut manual: tarik titik biru langsung di foto, lalu klik **Scan dokumen**.
- Foto asli dan hasil scan ditampilkan berdampingan.
- Lima versi hasil: diperjelas, berwarna, grayscale, hitam-putih global (Otsu), hitam-putih adaptif.
- Unduh hasil sebagai PNG, JPG, atau PDF.

## Cara kerja singkat

1. **Preprocessing:** grayscale dan Gaussian blur.
2. **Deteksi dokumen:** Canny edge detection dengan ambang otomatis, lalu pencarian kontur terbesar menjadi empat titik sudut. Jika gagal, dipakai GrabCut sebagai cadangan.
3. **Pengecekan bentuk:** jika bentuk hasil deteksi janggal, deteksi diulang pada foto yang dicerahkan.
4. **Perspective transform:** dokumen diluruskan menjadi tampak depan.
5. **Peningkatan kualitas:** koreksi pencahayaan, sharpening, dan thresholding.

## Struktur proyek

| File | Isi |
| --- | --- |
| `main.py` | Antarmuka Streamlit (program utama) |
| `pipeline.py` | Penghubung modul deteksi dan peningkatan kualitas |
| `detection.py` | Modul deteksi dokumen dan empat titik sudut |
| `enhancement.py` | Perspective transform, grayscale, sharpening, thresholding |
| `requirements.txt` | Daftar paket Python |

## Menjalankan di komputer sendiri

Butuh Python 3.12 atau lebih baru.

```
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

Aplikasi terbuka di `http://localhost:8501`.

## Keterbatasan

- Deteksi otomatis bisa meleset pada foto yang redup, kertas yang sangat miring, atau latar yang bercorak/gelap. Untuk kasus itu gunakan koreksi sudut manual.
- Foto diproses satu per satu.
- Foto contoh tidak disertakan di repositori ini.
- Jangan mengunggah dokumen pribadi ke versi online. Aplikasi tidak menyimpan foto, tetapi server bersifat publik.

## Tim

| Peran | Nama |
| --- | --- |
| Anggota 1 – Core Computer Vision | Fathin Tsamratul Putri |
| Anggota 2 – Dataset & Image Enhancement | Nafila Ajmal |
| Anggota 3 – Integrasi & Interface | Teresia Denia Primisani |
| Anggota 4 – Testing, Evaluasi & Dokumentasi | Nurjiha |
