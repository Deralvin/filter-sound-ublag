# Filter Kaugoreskan

Webcam filter deteksi gestur tangan real-time pakai MediaPipe + OpenCV. Tunjukkan gestur, muncul efek.

## Gestur & Efek

| Gestur | Efek |
|--------|------|
| Jempol ke bawah | Hujan (streak air, cipratan, tint biru, kilat) |
| Love (finger-heart 1 tangan / heart 2 tangan) | Hati bertebaran dari tengah tangan |
| Rock `\m/` (telunjuk + kelingking) | Disko (lantai menari, laser berputar, bola disko, kambing & pet joget, kucing kicau-mania di atas kepala) |

## Kontrol

- `q` — keluar

## Syarat

- Python 3.9+
- Dependensi: `opencv-python`, `mediapipe`, `Pillow`
- Webcam
- Model `hand_landmarker.task` di folder ini

## Setup

```bash
pip install opencv-python mediapipe Pillow
curl -sL -o hand_landmarker.task \
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
```

## Jalankan

```bash
python3 hand_effects.py
```

## Aset (opsional, untuk efek disko)

GIF dimuat dari path berikut saat startup. Kalau tidak ada, efek disko tetap jalan tanpa aset itu.

- `~/Downloads/kicau-mania-scuba-kicau.gif` — kucing di atas kepala
- `~/Downloads/01958e3c1eedc93ab60dd3dac471afce.gif` — pet yang jalan di lantai

Ubah path lewat konstanta `CAT_GIF` / `PET_GIF` di bagian atas `hand_effects.py`.

## Catatan

- Gestur dideteksi lewat rasio jarak ujung jari ke pergelangan (tahan rotasi tangan).
- Bidikan dikaca-mirror biar intuitif.
- Butuh izin kamera pada OS.

## Struktur

```
hand_effects.py        deteksi gestur + efek
hand_landmarker.task   model MediaPipe (unduh via curl di atas)
```
