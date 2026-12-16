# Prediksi Harga Produk Tokopedia

Aplikasi Streamlit untuk memperkirakan harga produk Tokopedia (Tugas Praktikum 10 Data Mining).

## File
- `app.py` : kode aplikasi
- `model_harga.pkl` : pipeline preprocessing dan model
- `requirements.txt` : daftar library beserta versinya

## Cara menjalankan
```
pip install -r requirements.txt
streamlit run app.py
```

## Keterangan model
- Algoritma: Regresi Linear Berganda, target ditransformasi logaritma
- Input: Rating, Diskon (%), Jumlah terjual, Jumlah ulasan, Lokasi toko
- Preprocessing: imputasi median dan StandardScaler (numerik), OneHotEncoder (lokasi)
- Data: 29.103 baris setelah duplikat dihapus, pembagian 80:20 (random_state=42)
- Evaluasi data uji: MAE Rp 1.139.470, RMSE Rp 13.414.078, R2 -0,006

## Keterbatasan
R2 mendekati nol: kelima input hampir tidak menjelaskan variasi harga. Hasil prediksi hanya estimasi kasar.

## Tautan aplikasi
[Prediksi Harga Produk Tokopedia](https://prediksi-harga-tuprak10-dm.streamlit.app/)
