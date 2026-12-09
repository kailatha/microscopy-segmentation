# Menjalankan & Deploy Microscopy Segmentation (NiceGUI)

Struktur yang dibutuhkan app:

```
microscopy-segmentation/
├── app.py                        # aplikasi NiceGUI
├── requirements_app.txt
├── muvit_micro/                  # paket model (dari notebooks/viskom.ipynb)
├── model/
│   ├── best.pt                   # checkpoint
│   ├── metrics.json              # threshold/min_size hasil tuning + skor test
│   └── history.csv               # opsional, untuk kurva pelatihan
├── runs/<nama_run>/metrics.json  # opsional, run lain untuk perbandingan
├── examples/                     # opsional, contoh gambar (.tif/.png/.jpg)
└── notebooks/viskom.ipynb        # notebook training
```

Variabel environment yang dipakai `app.py`:

| Variabel | Fungsi | Default |
|---|---|---|
| `PORT` | port server | `8080` |
| `NO_BROWSER` | isi apa saja agar browser tidak dibuka otomatis (server/Kaggle/Docker) | kosong |

---

## 1. Lokal (Windows)

```powershell
cd "d:\UNIVERSITAS DIPONEGORO\SMT 7\Visi Komputer\Project\microscopy-segmentation"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124   # GPU NVIDIA
pip install -r requirements_app.txt
python app.py
```

Browser terbuka otomatis di http://localhost:8080. Hentikan dengan **Ctrl + C**.

---

## 2. Kaggle / Google Colab (lewat tunnel)

Di Kaggle, aktifkan **Settings → Internet: On**. Salin/clone proyek ke
`/kaggle/working/microscopy-segmentation` (Colab: `/content/microscopy-segmentation`).

### Opsi A — cloudflared (tanpa akun, tanpa password)

```python
%cd /kaggle/working/microscopy-segmentation
!pip install -q -r requirements_app.txt
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
!chmod +x cloudflared

!NO_BROWSER=1 PORT=8080 nohup python app.py > app.log 2>&1 &
!nohup ./cloudflared tunnel --url http://localhost:8080 > cloudflared.log 2>&1 &

import time, re; time.sleep(12)
print(re.findall(r"https://[-a-z0-9]+\.trycloudflare\.com", open("cloudflared.log").read()))
```

### Opsi B — localtunnel

```python
%cd /kaggle/working/microscopy-segmentation
!pip install -q -r requirements_app.txt
!NO_BROWSER=1 PORT=8080 nohup python app.py > app.log 2>&1 &
!curl -s https://loca.lt/mytunnelpassword   # "password" (IP publik) untuk halaman localtunnel
!npx --yes localtunnel --port 8080
```

> Tunnel hanya hidup selama sesi notebook berjalan. Jika app error, lihat `app.log`.

---

## 3. Hugging Face Spaces (SDK Docker)

NiceGUI berjalan di Spaces lewat **SDK Docker** (port 7860).

1. Buat Space baru di https://huggingface.co/new-space → pilih **Docker → Blank**.
2. Clone repo Space dan salin file proyek:

   ```bash
   git clone https://huggingface.co/spaces/<username>/<nama-space>
   cd <nama-space>
   cp -r ../microscopy-segmentation/{app.py,muvit_micro,model,examples,requirements_app.txt} .
   ```

3. Tambahkan `Dockerfile`:

   ```dockerfile
   FROM python:3.11-slim
   WORKDIR /app
   COPY requirements_app.txt .
   RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements_app.txt
   COPY . .
   ENV PORT=7860 NO_BROWSER=1
   EXPOSE 7860
   CMD ["python", "app.py"]
   ```

4. Header `README.md` Space:

   ```yaml
   ---
   title: Microscopy Segmentation
   emoji: 🔬
   colorFrom: purple
   colorTo: gray
   sdk: docker
   app_port: 7860
   pinned: false
   ---
   ```

5. File > 10 MB (`best.pt`, contoh TIFF) **wajib** lewat Git LFS:

   ```bash
   git lfs install
   git lfs track "*.pt" "*.pth" "*.tif" "*.tiff"
   git add .gitattributes
   git add .
   git commit -m "Microscopy Segmentation demo"
   git push
   ```

6. Tunggu build selesai di tab **Logs**. Di hardware CPU gratis, inferensi gambar ±3000 px
   memakan sekitar 1–3 menit (app menampilkan peringatan ini).
