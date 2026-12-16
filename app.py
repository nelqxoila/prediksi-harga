import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Harga Produk", page_icon="🛒", layout="centered")

MODEL_PATH = "model_harga.pkl"


@st.cache_resource
def muat_model(path):
    """Memuat model sekali saja dan menyimpannya di cache."""
    return joblib.load(path)


def rupiah(nilai):
    return "Rp " + f"{nilai:,.0f}".replace(",", ".")


# Penanganan error saat memuat model
try:
    paket = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"File model '{MODEL_PATH}' tidak ditemukan. Letakkan satu folder dengan app.py.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

st.title("🛒 Prediksi Harga Produk Tokopedia")
st.write("Isi data produk untuk memperoleh perkiraan harga.")

# Lima input: empat numerik dan satu kategorikal
rating = st.number_input("Rating", 0.0, 5.0, 4.8, step=0.1)
diskon = st.number_input("Diskon (%)", 0, 100, 10, step=1)
terjual = st.number_input("Jumlah terjual", 0, 1000000, 100, step=10)
ulasan = st.number_input("Jumlah ulasan", 0, 1000000, 25, step=5)
lokasi = st.selectbox("Lokasi toko", paket["daftar_lokasi"])

if st.button("Prediksi Harga"):
    # Validasi input
    if rating == 0:
        st.error("Rating tidak boleh 0. Isi rating antara 0,1 sampai 5.")
    elif ulasan > terjual:
        st.error("Jumlah ulasan tidak boleh lebih besar dari jumlah terjual.")
    else:
        nilai = {
            "Rating": rating,
            "Diskon (%)": diskon,
            "Terjual_num": terjual,
            "Jumlah_Ulasan_num": ulasan,
            "Lokasi": lokasi,
        }
        luar = [k for k, batas in paket["batas_umum"].items() if nilai[k] > batas]
        if luar:
            st.warning(
                "Nilai " + ", ".join(luar) + " jauh di atas kebanyakan data latih. "
                "Prediksi kurang andal."
            )

        # Penanganan error saat prediksi
        try:
            hasil = float(paket["pipeline"].predict(pd.DataFrame([nilai]))[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            st.subheader("Hasil Prediksi")
            st.metric("Perkiraan harga", rupiah(max(hasil, 0)))
            st.caption("Hanya estimasi kasar. Harga sangat dipengaruhi jenis produk, yang tidak menjadi input model.")

# Informasi model dan visualisasi
st.divider()
st.subheader("Informasi Model")
m = paket["metrik"]
st.write("Algoritma: Regresi Linear Berganda (target ditransformasi logaritma)")
st.write("Dataset: produk Tokopedia, " + f"{paket['jumlah_data']:,}".replace(",", ".") + " baris setelah duplikat dihapus")
st.table(pd.DataFrame(
    {"Nilai": [rupiah(m["MAE"]), rupiah(m["RMSE"]), f"{m['R2']:.4f}"]},
    index=["MAE", "RMSE", "R2"],
))

st.write("Median harga (Rp) per lokasi toko")
st.bar_chart(pd.Series(paket["median_harga_lokasi"], name="Median harga"))
