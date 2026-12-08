"""
app.py  --  Aplikasi web segmentasi laptop (Tahap 3)
---------------------------------------------------------
Menjalankan di komputer sendiri:
    pip install -r requirements.txt
    streamlit run app.py

Tiga aturan aplikasi yang dipatuhi berkas ini:
  1. Satu kasus, bukan satu berkas. Pengguna mengisi nilai untuk satu baris
     data, lalu menerima satu jawaban. Tidak ada unggahan CSV.
  2. Memberi informasi yang belum diketahui pengguna: segmen mana yang paling
     mirip dengan polanya, dan apa ciri segmen itu.
  3. Memakai scaler yang disimpan, dengan transform. Model tidak dilatih
     ulang di dalam aplikasi.
"""
from __future__ import annotations

import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Segmentasi Laptop K-Means', layout='wide')


@st.cache_resource
def muat():
    model = joblib.load('model/model.pkl')
    scaler = joblib.load('model/scaler.pkl')
    fitur = joblib.load('model/fitur.pkl')
    with open('model/segmen.json', encoding='utf-8') as f:
        info = json.load(f)
    return model, scaler, fitur, info


try:
    model, scaler, fitur, info = muat()
except FileNotFoundError:
    st.error('Berkas model belum ada. Jalankan dulu Bagian 6 notebook '
             'Pertemuan 14, lalu commit folder model/.')
    st.stop()

NAMA = info['nama_segmen']
# Saran tindakan diisi di sel 6.3. Dipakai .get agar aplikasi tetap berjalan
# pada segmen.json lama yang belum memuatnya.
TINDAKAN = info.get('tindakan_disarankan', {})
PROFIL = pd.DataFrame(info['profil_relatif'])      # baris fitur, kolom klaster
MASUKAN = {m['kolom']: m for m in info['masukan']}

# [PERUBAHAN] Daftar fitur biner (hanya bernilai 0 atau 1).
# Nama kolom ini sama persis dengan nama di fitur.pkl dan dataset, jadi
# urutan serta nama fitur untuk model K-Means tidak ikut berubah.
FITUR_BINER = {'Has_HDD', 'Has_SSD', 'Touchscreen', 'IPS'}

# [PERUBAHAN] Berat (155 nilai berbeda) dan harga (791 nilai berbeda) terlalu
# banyak untuk dijadikan daftar pilihan, jadi tetap berupa kotak angka. Namun
# langkahnya disesuaikan dengan data: berat 2 angka di belakang koma (0,01 kg)
# dan harga naik per 1 euro, bukan lagi langkah acak seperti 6,99.
LANGKAH_ANGKA = {'Weight_kg': 0.01, 'Price_euros': 1.0}

# [PERUBAHAN] Ukuran layar, RAM, kecepatan prosesor, dan total penyimpanan di
# data pelatihan (data_bersih.csv) hanya memiliki nilai tertentu, bukan angka
# bebas. Contoh: RAM 8 atau 12 GB, tidak pernah 8,48 GB; layar 15,6 inci,
# tidak pernah 15,84 inci. Karena itu pengguna cukup memilih dari nilai yang
# memang ada di data, supaya masukan tetap sesuai dengan data yang dipakai
# melatih K-Means dan hasil segmennya dapat dipercaya.
# Daftar ini disalin dari nilai unik kolom yang bersangkutan di data.
PILIHAN_DISKRIT = {
    'Inches': [10.1, 11.3, 11.6, 12.0, 12.3, 12.5, 13.0, 13.3, 13.5, 13.9,
               14.0, 14.1, 15.0, 15.4, 15.6, 17.0, 17.3, 18.4],
    'CPU_GHz': [0.95, 1.0, 1.1, 1.2, 1.3, 1.44, 1.5, 1.6, 1.8, 1.9, 1.92,
                2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.1,
                3.2, 3.6],
    'Ram_GB': [2, 4, 6, 8, 12, 14],
    'Storage_GB': [8, 16, 32, 64, 128, 180, 240, 256, 500, 508, 512, 756,
                   768, 1024, 1088, 1152, 1280, 1536, 2048, 2176],
}

# ---------------------------------------------------------------- sidebar
st.sidebar.header('Tentang model ini')
st.sidebar.metric('Jumlah segmen', info['k'])
st.sidebar.metric('Silhouette Score', f"{info['silhouette']:.3f}")
st.sidebar.metric('Jumlah fitur', len(fitur))
st.sidebar.caption(
    f"Dilatih pada {info['jumlah_baris']:,} baris data. Jumlah segmen dan "
    f"himpunan fitur ({info.get('himpunan_fitur', '-')}) ditetapkan lewat "
    f"{info.get('asal_keputusan', 'keputusan kelompok')}; "
    f"scikit-learn {info.get('versi_sklearn', '-')}."
)

st.title('Segmentasi Laptop Berdasarkan Spesifikasi')
st.write(
    'Isi spesifikasi **satu** laptop. Aplikasi akan '
    'menunjukkan segmen mana yang paling mirip dengan pola itu, ciri khas '
    'segmen tersebut, dan posisi nilai yang Anda isi dibanding rata-rata '
    'seluruh laptop.'
)

# ------------------------------------------------------------------- form
with st.form('satu_kasus'):
    st.subheader('Spesifikasi satu laptop')
    kolom = st.columns(3)
    nilai = {}
    for i, f in enumerate(fitur):
        m = MASUKAN[f]
        # [PERUBAHAN] Fitur biner memakai pilihan Ya/Tidak, bukan angka
        # desimal. Sebelumnya pengguna bisa mengisi 0,06 atau 0,96 padahal
        # SSD, HDD, layar sentuh, dan IPS hanya punya dua kondisi.
        if f in FITUR_BINER:
            # Judul tanpa "(0/1)" agar pengguna tidak melihat angka teknis.
            # Pilihan yang disimpan adalah 1 (Ya) dan 0 (Tidak), sama
            # seperti nilai pada dataset saat K-Means dilatih. Nilainya
            # berupa integer, sehingga langsung cocok dengan scaler/model.
            # Pilihan awal mengikuti nilai awal lama (m['awal']) agar
            # tampilan pertama aplikasi tidak berubah.
            nilai[f] = int(kolom[i % 3].selectbox(
                m['label'],
                options=[1, 0],
                index=0 if int(m['awal']) == 1 else 1,
                format_func=lambda x: 'Ya' if x == 1 else 'Tidak',
                help='Pilih Ya atau Tidak. Ya dikirim ke model sebagai 1, '
                     'Tidak dikirim sebagai 0.',
            ))
            continue   # fitur biner selesai, lanjut ke fitur berikutnya
        # [PERUBAHAN] RAM dan Storage memakai daftar pilihan sesuai data.
        if f in PILIHAN_DISKRIT:
            opsi = PILIHAN_DISKRIT[f]
            # Pilihan awal = nilai awal lama (RAM 8, Storage 500); jika tidak
            # ada di daftar, dipakai nilai yang paling dekat.
            awal = min(opsi, key=lambda v: abs(v - m['awal']))
            judul = f"{m['label']} ({m['satuan']})" if m['satuan'] else m['label']
            # float() agar tipe angka sama seperti sebelumnya saat masuk
            # ke scaler dan model K-Means (nilainya tidak berubah).
            nilai[f] = float(kolom[i % 3].selectbox(
                judul,
                options=opsi,
                index=opsi.index(awal),
                help='Pilih salah satu nilai yang ada pada data pelatihan.',
            ))
            continue   # selesai, lanjut ke fitur berikutnya
        # Fitur angka kontinu (berat dan harga) tetap kotak angka.
        judul = f"{m['label']} ({m['satuan']})" if m['satuan'] else m['label']
        # Langkah mengikuti data untuk berat dan harga (lihat LANGKAH_ANGKA).
        langkah = LANGKAH_ANGKA.get(
            f, max((m['maks'] - m['min']) / 100, 0.001))
        nilai[f] = kolom[i % 3].number_input(
            judul,
            min_value=float(m['min']),
            max_value=float(m['maks']),
            value=float(m['awal']),
            step=float(langkah),
            format='%.2f',
            help=f"Rentang pada data pelatihan: {m['min']:,.2f} "
                 f"sampai {m['maks']:,.2f}",
        )
    kirim = st.form_submit_button('Tentukan segmen')

# ------------------------------------------------------------------ hasil
if kirim:
    # [PERUBAHAN] Pengaman: pastikan keempat fitur biner benar-benar 0 atau 1
    # (integer) sebelum masuk ke scaler dan model K-Means.
    for f in FITUR_BINER & set(fitur):
        assert nilai[f] in (0, 1), f'{f} harus 0 atau 1'
    X = pd.DataFrame([nilai])[fitur]      # urutan kolom dari fitur.pkl
    X_skala = scaler.transform(X)         # transform, BUKAN fit_transform
    klaster = int(model.predict(X_skala)[0])

    st.success(f'Segmen {klaster} — {NAMA[str(klaster)]}')

    saran = TINDAKAN.get(str(klaster), '')
    if saran:
        st.markdown(f'**Saran tindakan:** {saran}')

    kiri, kanan = st.columns(2)

    with kiri:
        st.subheader('Ciri khas segmen ini')
        st.caption('Simpangan rata-rata segmen terhadap rata-rata seluruh '
                   'laptop, dalam satuan simpangan baku.')
        ciri = PROFIL[str(klaster)].sort_values(key=abs, ascending=False).head(6)
        st.dataframe(pd.DataFrame({
            'Ciri': [MASUKAN[f]['label'] for f in ciri.index],
            'Simpangan': ciri.to_numpy().round(2),
            'Arah': ['di atas rata-rata' if v > 0 else 'di bawah rata-rata'
                     for v in ciri],
        }), hide_index=True)

    with kanan:
        st.subheader('Posisi nilai yang Anda isi')
        st.caption('Berapa simpangan baku nilai Anda dari rata-rata '
                   'seluruh laptop.')
        posisi = []
        for f in fitur:
            m = MASUKAN[f]
            z = (nilai[f] - m['rata']) / m['sd'] if m['sd'] else 0.0
            posisi.append({'Ciri': m['label'], 'Nilai': nilai[f],
                           'Simpangan': round(z, 2)})
        pos = pd.DataFrame(posisi)
        pos = pos.reindex(pos['Simpangan'].abs().sort_values(
            ascending=False).index).head(6)
        st.dataframe(pos, hide_index=True)

    st.subheader('Seluruh segmen')
    st.caption('Kolom yang sedang terpilih ditandai pada judulnya.')
    tampil = PROFIL.copy()
    tampil.index = [MASUKAN[f]['label'] for f in tampil.index]
    tampil.columns = [f'Segmen {c}' + (' (terpilih)' if int(c) == klaster else '')
                      for c in tampil.columns]
    st.dataframe(tampil)

    for nomor, nm in NAMA.items():
        jml = info['jumlah_anggota'][nomor]
        baris = (f"**Segmen {nomor} — {nm}**  \n"
                 f"{jml:,} laptop "
                 f"({jml / info['jumlah_baris'] * 100:.1f}% dari data pelatihan)")
        if TINDAKAN.get(nomor):
            baris += f"  \nSaran tindakan: {TINDAKAN[nomor]}"
        st.markdown(baris)

    st.info(info['keterbatasan'])
else:
    st.caption('Isi formulir di atas, lalu tekan tombol untuk melihat hasilnya.')
