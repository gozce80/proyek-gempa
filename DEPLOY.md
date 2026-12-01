# Langkah Deploy ke Streamlit Community Cloud

## 1. Pastikan struktur folder benar
proyek-gempa/
├── app.py
├── requirements.txt
├── packages.txt
├── .streamlit/config.toml
├── .gitignore
└── data/
    └── katalog_gempa.csv      <- WAJIB ada, dan ikut di-upload ke GitHub

## 2. Upload ke GitHub
1. Buat repository baru di github.com (misalnya `proyek-gempa`).
2. Upload semua isi folder `proyek-gempa` (termasuk folder `data/` dan `.streamlit/`).
   Cara paling mudah: tombol "Add file > Upload files" di halaman repository.
3. Klik "Commit changes".

Catatan: Streamlit Community Cloud gratis untuk repository publik. Untuk repository privat, akun GitHub harus diberi izin dari Streamlit.

## 3. Deploy
1. Buka https://share.streamlit.io lalu login dengan GitHub.
2. Klik "Create app" > "Deploy a public app from GitHub".
3. Isi:
   - Repository: username/proyek-gempa
   - Branch: main
   - Main file path: app.py
4. Klik "Advanced settings", pilih Python 3.12 (disarankan untuk cartopy), lalu klik "Save".
5. Klik "Deploy" dan tunggu beberapa menit.
6. Link aplikasi berbentuk https://<nama>.streamlit.app.

## 4. Jika gagal
Buka "Manage app" > "Logs" untuk melihat error.
- FileNotFoundError katalog_gempa.csv: cek CSV ada di folder data/ di GitHub.
- ModuleNotFoundError: nama library kurang di requirements.txt.
- Error geos/proj/cartopy: cek packages.txt sudah ada dan isinya benar.
- Setelah memperbaiki file, cukup commit ulang ke GitHub. Streamlit akan otomatis deploy ulang.
  Jika tidak berjalan, klik "Reboot app" di menu aplikasi.
