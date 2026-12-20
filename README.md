# Understanding Intrusion Detection (Re-Implementation)

Implementasi ulang pipeline *Network Intrusion Detection System (IDS)* dari notebook Kaggle [Understanding Intrusion detection](https://www.kaggle.com/code/anirudh257/understanding-intrusion-detection) oleh Anirudh Thatipelli (disalin dari Nidhi Rastogi) menggunakan `scikit-learn` versi modern (1.4+).

## Identitas
- **Nama / NIM**: Rifqi Hemas Pratama / 2311102302
- **Sumber Notebook**: https://www.kaggle.com/code/anirudh257/understanding-intrusion-detection
- **Dataset**: NSL-KDD (`what0919/intrusion-detection` — `Train_data.csv` & `test_data.csv`)

## Struktur Repositori
```text
understanding-intrusion-detection/
├── src/
│   └── intrusion_detection.py          # Script utama pipeline IDS (reproducible)
├── understanding_intrusion_detection.ipynb  # Jupyter Notebook interaktif
├── outputs/
│   ├── metrics.json                    # Ringkasan skor, waktu latih, & classification report
│   ├── run_output.txt                  # Log terminal hasil eksekusi
│   ├── std_smallest_features.png       # Grafik 10 fitur kontinu dengan std terkecil
│   ├── correlation_heatmap.png         # Heatmap korelasi fitur terpilih ensemble
│   ├── model_comparison.png            # Perbandingan akurasi antar tahap seleksi fitur
│   └── confusion_matrix_best.png       # Confusion matrix model final terbaik (ExtraTrees)
├── report/
│   └── Laporan_Understanding_Intrusion_Detection_Rifqi_Hemas_Pratama.pdf
├── requirements.txt
├── .gitignore
└── README.md
```

## Penyesuaian Modernisasi `scikit-learn`
Notebook asli ditulis pada tahun 2021 sehingga beberapa parameter telah usang (*deprecated* / dihapus) pada `scikit-learn >= 1.4`:
1. `AdaBoostClassifier`: `base_estimator=DecisionTreeClassifier()` diganti menjadi `estimator=DecisionTreeClassifier(random_state=42)`.
2. `RandomForestClassifier` & `ExtraTreesClassifier`: `max_features='auto'` diganti menjadi `max_features='sqrt'`.
3. `GradientBoostingClassifier`: `loss='deviance'` diganti menjadi `loss='log_loss'` dan `max_features='auto'` diganti menjadi `max_features=None`.
4. `LabelEncoder`: menggunakan `fit_transform()` pada data latih dan `transform()` pada data uji agar pemetaan kelas konsisten.
5. Evaluasi diperkaya dengan `classification_report` (*precision*, *recall*, *F1-score*) serta *confusion matrix* untuk mendeteksi dampak *class imbalance*.

## Ringkasan Hasil Eksekusi Lokal

| Model | First Model (40 fitur) | Second Model (`stdrop`, 31 fitur) | Final Model (`cordrop`, 18 fitur) |
| :--- | :---: | :---: | :---: |
| `LinearRegression` ($R^2$) | -0.020413 | — | -0.000926 |
| `AdaBoostClassifier` | 75.98% | 73.67% | 75.23% |
| `RandomForestClassifier` | **77.06%** | **75.87%** | 76.18% |
| `ExtraTreesClassifier` | 76.10% | 75.66% | **76.79%** |
| `GradientBoostingClassifier` | 76.82% | 75.07% | 75.20% |
| `MLPClassifier` | — | — | 42.18% |

## Cara Menjalankan
1. Unduh dataset `Train_data.csv` dan `test_data.csv` dari [Kaggle](https://www.kaggle.com/datasets/what0919/intrusion-detection) lalu simpan di folder `data/`.
2. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan script utama:
   ```bash
   python src/intrusion_detection.py
   ```
   Atau buka `understanding_intrusion_detection.ipynb` melalui Jupyter Notebook / VS Code.
