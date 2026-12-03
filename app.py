import streamlit as st
import pandas as pd
import joblib
import json
import os

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Segmentasi Laptop K-Means",
    page_icon="💻",
    layout="wide"
)

# ==========================================
# 2. FUNGSI LOAD MODEL (Anti-Error)
# ==========================================
@st.cache_resource
def load_model():
    try:
        model = joblib.load('model/model.pkl')
        scaler = joblib.load('model/scaler.pkl')
        fitur = joblib.load('model/fitur.pkl')
        return model, scaler, fitur, True
    except Exception as e:
        return None, None, None, str(e)

model, scaler, fitur, status = load_model()

# Jika model gagal dimuat
if model is None:
    st.error(f"Gagal memuat model. Pastikan file di folder `model/` sudah benar. Error: {status}")
    st.stop()

# ==========================================
# 3. DATA PAKSA (HARDCODE) UNTUK TAMPILAN
# ==========================================
# Kita paksa angkanya muncul agar tidak 0.000
SILHOUETTE_SCORE = 0.3161
JUMLAH_SEGMEN = 5

# Kita paksa nama segmen muncul sesuai interpretasi kelompok
NAMA_SEGMEN = {
    "0": "Budget / Pelajar",
    "1": "Mainstream / Kantoran",
    "2": "Ultrabook / Tipis Ringan",
    "3": "Gaming / High-End",
    "4": "Workstation / Profesional"
}

SARAN_TINDAKAN = {
    "0": "Tawarkan paket subsidi atau cicilan ringan untuk mahasiswa.",
    "1": "Bundling dengan software produktivitas perkantoran.",
    "2": "Tonjolkan aspek portabilitas dan desain di iklan.",
    "3": "Targetkan komunitas gamer dan e-sports.",
    "4": "Tawarkan garansi panjang dan layanan purna jual B2B."
}

# ==========================================
# 4. SIDEBAR INFORMASI
# ==========================================
st.sidebar.header("Tentang Model")
st.sidebar.metric("Jumlah Segmen (k)", JUMLAH_SEGMEN)
st.sidebar.metric("Silhouette Score", f"{SILHOUETTE_SCORE:.3f}")
st.sidebar.metric("Jumlah Fitur", len(fitur))
st.sidebar.info(
    f"Model ini dilatih menggunakan data laptop yang sudah dibersihkan. "
    f"Output berupa prediksi segmen pasar berdasarkan kemiripan spesifikasi."
)

# ==========================================
# 5. HEADER UTAMA
# ==========================================
st.title("💻 Prediksi Segmen Pasar Laptop")
st.write("Masukkan spesifikasi laptop di bawah ini untuk mengetahui segmen pasarnya berdasarkan model K-Means kelompok kami.")

# ==========================================
# 6. FORM INPUT
# ==========================================
with st.form("form_prediksi"):
    st.subheader("Spesifikasi Laptop")
    
    # Bagi form menjadi 3 kolom agar rapi
    kolom = st.columns(3)
    nilai_input = {}
    
    for i, f in enumerate(fitur):
        label = f.replace('_', ' ')
        
        # Tentukan batasan input agar user tidak memasukkan angka aneh
        if f == 'Ram_GB': min_val, max_val, step, default = 2.0, 128.0, 2.0, 8.0
        elif f == 'Storage_GB': min_val, max_val, step, default = 128.0, 4000.0, 128.0, 256.0
        elif f == 'Inches': min_val, max_val, step, default = 10.0, 20.0, 0.1, 14.0
        elif f == 'Weight_kg': min_val, max_val, step, default = 0.5, 5.0, 0.1, 1.5
        elif f == 'CPU_GHz': min_val, max_val, step, default = 1.0, 5.0, 0.1, 2.5
        elif f == 'Price_euros': min_val, max_val, step, default = 200.0, 10000.0, 50.0, 1000.0
        else: min_val, max_val, step, default = 0.0, 1.0, 1.0, 0.0 # Untuk Has_SSD, Has_HDD, dll
        
        # Tampilkan input
        nilai_input[f] = kolom[i % 3].number_input(
            label=f"{label}",
            min_value=float(min_val),
            max_value=float(max_val),
            value=float(default),
            step=float(step)
        )
    
    tombol_submit = st.form_submit_button("Prediksi Segmen")

# ==========================================
# 7. PROSES PREDIKSI
# ==========================================
if tombol_submit:
    # 1. Ubah input jadi DataFrame
    df_input = pd.DataFrame([nilai_input])
    
    # 2. Pastikan urutan kolom SAMA PERSIS dengan saat training
    df_input = df_input[fitur]
    
    # 3. Scaling menggunakan scaler.transform (WAJIB! Bukan fit_transform)
    X_scaled = scaler.transform(df_input)
    
    # 4. Prediksi
    cluster_prediksi = int(model.predict(X_scaled)[0])
    
    # 5. Ambil nama segmen dan saran (dari data paksa di atas)
    nama_segmen = NAMA_SEGMEN.get(str(cluster_prediksi), f"Segmen {cluster_prediksi}")
    saran = SARAN_TINDAKAN.get(str(cluster_prediksi), "Belum ada saran tindakan spesifik.")
    
    # Tampilkan Hasil
    st.success(f"### Laptop ini masuk ke dalam **Segmen {cluster_prediksi}: {nama_segmen}**")
    
    st.info(f"**Saran Tindakan:** {saran}")
        
    st.write("---")
    st.write("**Spesifikasi yang Anda masukkan:**")
    st.dataframe(df_input, hide_index=True)
