# Proposal Project Akhir MLOps

## Implementasi Experiment Tracking Menggunakan MLflow pada Analisis Komparatif Model Machine Learning untuk Klasifikasi Sentimen Ulasan Film IMDb

---

## Anggota Kelompok

| No | Nama | NIM |
|----|------|-----|
| 1 | Citra Agustin | 123450108 |
| 2 | Erma Daniar Safitri | 123450061 |
| 3 | Lia Hana Ichisasmita | 123450089 |
| 4 | Melinza Nabila | 123450122 |
| 5 | Anggi Puspita Ningrum | 123450012 |

---

## Deskripsi Project

Project ini membuat model untuk mengklasifikasikan sentimen ulasan film (positif atau negatif) menggunakan dataset **IMDb 50K Movie Reviews** dari Kaggle. Fokus project adalah proses MLOps-nya, yaitu bagaimana eksperimen dicatat, model dibandingkan, dipantau, dan dilatih ulang, bukan hanya mencari akurasi tertinggi.

## Rencana Garis Besar

1. **Data** — dataset dilacak dengan DVC, dibagi train/val/test, dan 20% data ditahan sebagai data baru untuk simulasi.
2. **Eksperimen** — melatih beberapa model (Logistic Regression, SVM, Naïve Bayes) dengan TF-IDF dan mencatat minimal 10 run di MLflow.
3. **Registry** — model terbaik didaftarkan ke MLflow Model Registry dengan alias `champion` dan `challenger`.
4. **Serving** — model dilayani lewat API sederhana (FastAPI) dengan endpoint `/health` dan `/predict`.
5. **CI/CD** — GitHub Actions menjalankan lint dan test setiap ada push.
6. **Monitoring** — membuat laporan data drift dengan Evidently pada data baru.
7. **Retraining** — melatih ulang model (v2) dan membandingkannya dengan v1.

## Output

- Repositori GitHub beserta README dan MODEL_CARD
- Eksperimen di MLflow (minimal 10 run) dan model di registry
- API sederhana (`/health` dan `/predict`)
- GitHub Actions yang berjalan hijau
- Laporan drift dan perbandingan model v1 vs v2
- Laporan teknis, slide presentasi, video demo, dan lembar kontribusi

## Pembagian Tugas

Tugas dibagi agar beban kerja tiap anggota seimbang (tiap anggota total 4 poin: mudah = 1, sedang = 2).

| Anggota | Tugas | Poin |
|---------|-------|------|
| Citra Agustin | Data dan DVC, validasi data (2) · unit test preprocessing dan validasi data (1) · README dan MODEL_CARD (1) | 4 |
| Erma Daniar Safitri | Eksperimen dan tracking MLflow, minimal 10 run (2) · tuning hyperparameter dengan Optuna (2) | 4 |
| Lia Hana Ichisasmita | API FastAPI `/health` dan `/predict` (2) · model registry alias champion/challenger (1) · API test (1) | 4 |
| Melinza Nabila | GitHub Actions CI (2) · lint (1) · model test (1) | 4 |
| Anggi Puspita Ningrum | Laporan drift Evidently dan aturan retraining (2) · retraining v2 dan perbandingan v1 vs v2 (2) | 4 |

**Tugas bersama:** setiap anggota menulis bagian laporan dan slide sesuai tugasnya, lalu semua ikut membuat video demo dan presentasi.