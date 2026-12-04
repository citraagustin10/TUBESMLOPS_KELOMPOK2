# TUBESMLOPS_KELOMPOK2
# 🎬 Implementasi Experiment Tracking Menggunakan MLflow pada Analisis Komparatif Model Machine Learning untuk Klasifikasi Sentimen Ulasan Film IMDb

## 📌 Deskripsi Proyek

Proyek ini berfokus pada penerapan Machine Learning Operations (MLOps) dalam pengembangan sistem klasifikasi sentimen ulasan film IMDb.

Pengembangan proyek mencakup pengelolaan data, experiment tracking, hyperparameter tuning, model serving, pengujian otomatis, serta monitoring model machine learning.

Implementasi dilakukan secara kolaboratif dengan pembagian tanggung jawab kepada setiap anggota kelompok untuk membangun alur kerja machine learning yang terstruktur, terukur, dan mudah direproduksi.

## 🎯 Tujuan Proyek

1. Menerapkan praktik MLOps dalam pengembangan model klasifikasi sentimen.
2. Melakukan pencatatan dan pengelolaan eksperimen menggunakan MLflow.
3. Melakukan hyperparameter tuning untuk memperoleh konfigurasi model terbaik.
4. Mengelola versi dataset dan model.
5. Mengimplementasikan model serving menggunakan FastAPI.
6. Menerapkan CI/CD dan automated testing.
7. Melakukan monitoring performa model serta mendeteksi data drift.

## 📊 Dataset

- **Nama Dataset:** IMDb Dataset of 50K Movie Reviews
- **Sumber:** Kaggle
- **Jumlah Data:** 50.000 review
- **Fitur:** Review teks film
- **Target:** Sentiment
- **Kelas:** Positive dan Negative

Dataset digunakan untuk membangun model klasifikasi sentimen berdasarkan teks ulasan film.

## 🛠️ Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman |
| Scikit-learn | Pengembangan model machine learning |
| MLflow | Experiment tracking |
| Optuna | Hyperparameter tuning |
| DVC | Data versioning |
| FastAPI | Model serving melalui API |
| GitHub Actions | CI/CD |
| Evidently | Monitoring dan data drift |

## 👥 Anggota dan Pembagian Tugas

| Anggota | NIM | Tanggung Jawab |
|---|---|---|
| Citra Agustin | 123450108 | Data Management dan DVC |
| Erma Daniar Safitri | 123450061 | MLflow Experiment Tracking dan Optuna Hyperparameter Tuning |
| Lia Hana Ichisasmita | 123450089 | FastAPI dan Model Registry |
| Melinza Nabila | 123450122 | CI/CD dan Testing |
| Anggi Puspita Ningrum | 123450012 | Monitoring dan Retraining |

## 🌿 Struktur Branch

Setiap anggota menggunakan branch masing-masing untuk mengembangkan bagian proyek sesuai pembagian tugas.

| Branch | Penanggung Jawab |
|---|---|
| `main` | Repository utama kelompok |
| `123450012` | Anggi Puspita Ningrum |
| `123450061` | Erma Daniar Safitri |
| `123450089` | Lia Hana Ichisasmita |
| `123450108` | Citra Agustin |
| `123450122` | Melinza Nabila |

## 📂 Struktur Repository

```text
TUBESMLOPS_KELOMPOK2/
│
├── README.md
├── data/
├── notebooks/
├── src/
├── models/
├── tests/
├── configs/
├── reports/
├── requirements.txt
└── .gitignore
```

*Struktur folder dapat disesuaikan dengan kebutuhan implementasi proyek.*

## 🔄 Alur Pengembangan

1. Data preparation dan data validation.
2. Pengembangan serta pelatihan model machine learning.
3. Experiment tracking menggunakan MLflow.
4. Hyperparameter tuning menggunakan Optuna.
5. Model registry dan deployment API.
6. Implementasi CI/CD dan automated testing.
7. Monitoring data drift dan evaluasi model.
8. Integrasi seluruh komponen MLOps.

## 📈 Status Pengembangan

- [ ] Data Management dan DVC
- [ ] MLflow Experiment Tracking
- [ ] Optuna Hyperparameter Tuning
- [ ] FastAPI dan Model Registry
- [ ] CI/CD dan Testing
- [ ] Monitoring dan Retraining
- [ ] Integrasi keseluruhan sistem

## 🔗 Repository

**GitHub Repository:**  
https://github.com/citraagustin10/TUBESMLOPS_KELOMPOK2.git

## 👩‍💻 Tim Pengembang

**Kelompok 2 — Tugas Besar MLOps**

Proyek ini dikembangkan secara kolaboratif sebagai implementasi praktik Machine Learning Operations pada sistem klasifikasi sentimen ulasan film IMDb.
