# Microscopy Segmentation

Segmentasi *functional tissue unit* (FTU) pada citra histologi memakai **MuViT** (Multi-Resolution Vision
Transformer), dilatih pada dataset Kaggle **HuBMAP + HPA – Hacking the Human Body**. Repo ini berisi kode
pelatihan, evaluasi, prediksi, dan aplikasi web interaktif berbasis **NiceGUI**.

<!-- Tambahkan screenshot aplikasi: simpan di docs/screenshot.png lalu hapus komentar baris di bawah -->
<!-- ![Tampilan aplikasi](docs/screenshot.png) -->

## Ringkasan

- **Tugas:** segmentasi semantik 6 kelas (latar + 5 FTU organ):
  glomerulus ginjal, kripta usus besar, alveolus paru, asinus kelenjar prostat, dan pulpa putih limpa.
- **Model:** encoder MuViT level resolusi `1, 4, 8` (crop 128 px per level) + decoder UNETR,
  encoder di-*pretrain* dengan Masked Autoencoder (MAE) multi-resolusi. Total ±17 juta parameter.
- **Input:** gambar histologi ±3000 × 3000 px, diperkecil ke skala 0.5 sebelum inferensi.

### Cara kerja singkat

Untuk setiap lokasi, model mengambil **crop berukuran sama dari beberapa level**: level 1 memberi detail sel,
level 4 dan 8 memberi konteks jaringan yang 4× dan 8× lebih luas. Posisi token dikodekan dengan RoPE berbasis
**koordinat dunia**, sehingga token dari level berbeda yang menutupi lokasi yang sama mendapat posisi yang
konsisten. Gambar besar diproses per tile lalu digabungkan.

## Hasil (split test)

Model `muvit_148_unetr_mae`, pascaproses hasil tuning di validasi: threshold **0.7**, ukuran objek minimum **800 px**.

| Metrik | Nilai |
|---|---|
| mDSC (rata-rata Dice kelas foreground) | 0.172 |
| Dice foreground | 0.352 |
| IoU foreground | 0.213 |
| mIoU | 0.106 |
| Akurasi klasifikasi organ per gambar | 0.302 |

| Organ (Dice per kelas) | Dice |
|---|---|
| Limpa — pulpa putih | 0.497 |
| Usus besar — kripta | 0.225 |
| Prostat — asinus kelenjar | 0.112 |
| Ginjal — glomerulus | 0.024 |
| Paru — alveolus | 0.000 |

**Keterbatasan:** skor masih rendah. Kelas paru tidak pernah terdeteksi dengan benar dan glomerulus ginjal
hampir tidak tersegmentasi, sedangkan limpa dan usus besar paling baik. Hasil demo di aplikasi sebaiknya
dibaca dengan mempertimbangkan angka-angka ini.

## Struktur repo

```
microscopy-segmentation/
├── app.py                  # aplikasi web NiceGUI
├── muvit_micro/            # paket model: data, model, inferensi, metrik
├── train_seg.py            # pelatihan segmentasi
├── pretrain_mae.py         # pretraining MAE multi-resolusi
├── evaluate.py             # evaluasi pada split train/val/test
├── predict.py              # prediksi folder / file gambar
├── summarize_results.py    # rangkum metrics.json semua run ke results.csv
├── model/
│   ├── best.pt             # checkpoint terbaik
│   └── metrics.json        # skor val/test + threshold & min_size hasil tuning
├── runs/                   # (opsional) run lain untuk perbandingan
├── examples/               # (opsional) contoh gambar untuk aplikasi
├── notebooks/viskom.ipynb  # notebook Kaggle: seluruh alur pelatihan
├── requirements_app.txt
└── DEPLOY.md               # panduan deploy (Kaggle/Colab tunnel, Hugging Face)
```

## Instalasi

Butuh Python 3.11–3.13. GPU NVIDIA disarankan; di CPU inferensi satu gambar bisa memakan 1–3 menit.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate

# 1) PyTorch — pilih sesuai perangkat di https://pytorch.org (contoh GPU CUDA 12.4):
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2) Dependensi lain
pip install -r requirements_app.txt
```

> **Torch sudah ter-install di Python global?** Tidak perlu mengunduh ulang (±2,5 GB). Buat venv yang memakai
> paket global: `python -m venv --system-site-packages .venv`, lalu jalankan langkah 2 saja.

## Menjalankan aplikasi

```bash
python app.py
```

Buka http://localhost:8080. Checkpoint `model/best.pt` dimuat otomatis.

| Tab | Isi |
|---|---|
| **Segmentasi** | Unggah gambar (TIFF/PNG/JPG) → jalankan → overlay & mask per kelas, organ terdeteksi, jumlah FTU, luas foreground, heatmap probabilitas, unduh mask/overlay/CSV, dan Dice terhadap mask ground truth. |
| **Multi-resolusi** | Klik lokasi pada gambar untuk melihat crop level 1, 4, dan 8 yang dilihat model. |
| **Hasil eksperimen** | Tabel dan grafik metrik test (mDSC, Dice per organ) serta kurva pelatihan bila ada `history.csv`. |
| **Tentang** | Penjelasan model, dataset, dan sitasi. |

Threshold, ukuran objek minimum, overlap tile, batch size, dan opasitas overlay bisa diatur di sidebar.
Variabel environment `PORT` (default `8080`) dan `NO_BROWSER=1` berguna saat dijalankan di server.

## Pelatihan & evaluasi

Seluruh alur dijalankan di Kaggle lewat [notebooks/viskom.ipynb](notebooks/viskom.ipynb). Ringkasnya:

```bash
DATA=/kaggle/input/hubmap-organ-segmentation

# 1) Pretraining MAE multi-resolusi (tanpa label)
python pretrain_mae.py --dataset hubmap --data_root $DATA --out runs/mae_148 --levels 1 4 8

# 2) Fine-tuning segmentasi dengan encoder dari MAE
python train_seg.py --dataset hubmap --data_root $DATA --splits runs/mae_148/splits.json \
    --pretrained_mae runs/mae_148 --out runs/muvit_148_unetr_mae --levels 1 4 8

# 3) Evaluasi pada split test
python evaluate.py --ckpt runs/muvit_148_unetr_mae/best.pt \
    --splits runs/muvit_148_unetr_mae/splits.json --split test --overlap 32

# 4) Prediksi gambar baru → <nama>_mask.png, <nama>_overlay.png, summary.csv
python predict.py --ckpt model/best.pt --input path/ke/gambar --out predictions

# 5) Rangkum semua run
python summarize_results.py runs
```

Ablasi yang tersedia di `train_seg.py`: resolusi tunggal (`--levels 1`), tanpa koordinat dunia
(`--naive_bbox`), dan head ViT (`--head vit`). `train_seg.py` menyimpan `best.pt`, `history.csv`, dan
`metrics.json` (berisi threshold & min_size hasil tuning di val) di folder `--out`.

## Deploy

Lihat [DEPLOY.md](DEPLOY.md) untuk menjalankan aplikasi di Kaggle/Colab lewat tunnel (cloudflared atau
localtunnel) dan deploy ke Hugging Face Spaces (SDK Docker).

`model/best.pt` berukuran ±68 MB, masih di bawah batas 100 MB per file GitHub. Untuk checkpoint yang lebih
besar, gunakan Git LFS (`git lfs track "*.pt"`).

## Sitasi

```bibtex
@inproceedings{muvit2026,
  title     = {MuViT: Multi-Resolution Vision Transformer},
  author    = {TODO: isi nama penulis sesuai paper},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}

@article{jain2023hubmap,
  title   = {Segmenting functional tissue units across human organs using community-driven
             development of generalizable machine learning algorithms},
  author  = {Jain, Yashvardhan and others},
  journal = {Nature Communications},
  volume  = {14},
  pages   = {4656},
  year    = {2023}
}
```

Dataset: [HuBMAP + HPA – Hacking the Human Body](https://www.kaggle.com/competitions/hubmap-organ-segmentation) (Kaggle).
