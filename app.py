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
from html import escape

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Segmentasi Laptop K-Means', page_icon='💻',
                   layout='wide')

# ======================================================================
# [PERUBAHAN TAMPILAN] Tema toko laptop.
# Bagian CSS di bawah HANYA mengubah warna, huruf, dan tata letak.
# Tidak ada hubungannya dengan model, scaler, atau hasil prediksi K-Means.
#   - Biru tua  : warna dasar toko elektronik.
#   - Kuning    : warna label harga di rak toko (dipakai untuk hasil segmen).
#   - Abu perak : warna latar, mirip bodi laptop aluminium.
# Warna sengaja ditulis tegas supaya tampilan sama di mode terang maupun gelap.
# ======================================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@600;700;800&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root{
  --navy:#0B1F3A; --ink:#13243D; --steel:#5A6B80; --silver:#E9EEF4;
  --line:#CBD5E1; --tag:#FFD23F; --putih:#FFFFFF;
}
.stApp{background:var(--silver);}
.stApp, .stApp p, .stApp li, .stApp label, .stApp span{
  font-family:'IBM Plex Sans','Segoe UI',Arial,sans-serif;
}
.stApp p, .stApp li{color:var(--ink);}
.stApp h1,.stApp h2,.stApp h3{
  font-family:'Archivo','Segoe UI',Arial,sans-serif; color:var(--navy);
  letter-spacing:-0.01em;
}
[data-testid="stHeader"]{background:transparent;}
.block-container{max-width:1180px; padding-top:1.6rem; padding-bottom:3rem;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p{
  color:var(--steel) !important;
}

/* ---- Sidebar */
[data-testid="stSidebar"]{background:var(--navy);}
[data-testid="stSidebar"] *{color:#E9EEF4 !important;}
[data-testid="stSidebar"] [data-testid="stMetricValue"]{
  color:var(--tag) !important; font-family:'Archivo',sans-serif; font-weight:800;
}

/* ---- Hero (judul toko) */
.hero{
  background:var(--navy); border-radius:14px; padding:26px 30px; margin-bottom:18px;
  display:flex; flex-wrap:wrap; gap:22px; align-items:center;
  justify-content:space-between; border-bottom:6px solid var(--tag);
}
.hero-teks{flex:1 1 420px;}
.hero-judul{
  font-family:'Archivo','Segoe UI',sans-serif; font-weight:800; color:#fff;
  font-size:clamp(1.6rem,3vw,2.4rem); line-height:1.1; margin:0 0 10px;
}
.hero-isi{color:#C9D4E3 !important; margin:0; max-width:62ch; line-height:1.55;}
.hero-isi b{color:#fff;}
.hero-angka{display:flex; gap:22px; flex-wrap:wrap;}
.hero-angka div{border-left:4px solid var(--tag); padding-left:10px;}
.hero-angka strong{
  display:block; color:#fff; font-family:'Archivo',sans-serif;
  font-size:1.5rem; line-height:1.1;
}
.hero-angka span{color:#9FB0C6 !important; font-size:.82rem;}

/* ---- Formulir spesifikasi (seperti lembar spesifikasi produk) */
[data-testid="stForm"]{
  background:var(--putih); border:1px solid var(--line); border-radius:12px;
  padding:6px 22px 20px;
}
.grup{
  display:flex; align-items:center; gap:12px; margin:18px 0 4px;
  font-family:'Archivo',sans-serif; font-weight:700; font-size:1rem;
  color:var(--navy);
}
.grup::after{content:''; flex:1; height:1px; background:var(--line);}
[data-testid="stWidgetLabel"] p{color:var(--ink) !important; font-weight:600;}
[data-testid="stWidgetLabel"] svg{fill:var(--steel) !important; color:var(--steel) !important;}

/* kolom isian dipaksa terang agar tulisan selalu terbaca */
[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stNumberInput"] [data-baseweb="base-input"],
[data-testid="stNumberInput"] input{
  background:#F6F8FB !important; color:var(--ink) !important;
  -webkit-text-fill-color:var(--ink) !important;
}
[data-testid="stNumberInput"] [data-baseweb="input"]{
  border:1px solid var(--line) !important; border-radius:8px !important;
}
[data-testid="stNumberInput"] button{
  background:#E2E8F0 !important; color:var(--ink) !important;
}
[data-testid="stNumberInput"] button svg{fill:var(--ink) !important;}
[data-baseweb="select"] > div{
  background:#F6F8FB !important; border:1px solid var(--line) !important;
  border-radius:8px !important;
}
[data-baseweb="select"] *{color:var(--ink) !important;}
[data-baseweb="select"] svg{fill:var(--steel) !important;}

/* tombol utama berbentuk label harga kuning */
[data-testid="stFormSubmitButton"] button{
  background:var(--tag); color:var(--navy); border:2px solid var(--navy);
  border-radius:8px; font-family:'Archivo',sans-serif; font-weight:700;
  padding:.55rem 1.6rem;
}
[data-testid="stFormSubmitButton"] button p{color:var(--navy) !important; font-weight:700;}
[data-testid="stFormSubmitButton"] button:hover{background:var(--navy); border-color:var(--navy);}
[data-testid="stFormSubmitButton"] button:hover p{color:var(--tag) !important;}

/* ---- Label harga: hasil segmen */
.label-harga{
  position:relative; background:var(--tag); color:var(--navy);
  clip-path:polygon(0 50%, 44px 0, 100% 0, 100% 100%, 44px 100%);
  padding:22px 26px 22px 84px; margin:18px 0 8px;
}
.label-harga::before{
  content:''; position:absolute; left:40px; top:50%; width:16px; height:16px;
  margin-top:-8px; border-radius:50%; background:var(--silver);
  box-shadow:inset 0 0 0 2px var(--navy);
}
.label-atas{
  display:flex; flex-wrap:wrap; justify-content:space-between;
  align-items:flex-end; gap:12px;
}
.label-segmen{font-family:'Archivo',sans-serif; font-weight:700; font-size:.95rem; color:var(--navy);}
.label-nama{
  font-family:'Archivo',sans-serif; font-weight:800; line-height:1.15;
  font-size:clamp(1.3rem,2.4vw,1.9rem); color:var(--navy); margin-top:2px;
}
.label-harga-isi{text-align:right;}
.label-harga-isi small{display:block; color:var(--navy); font-size:.8rem; font-weight:500;}
.label-harga-isi strong{
  font-family:'Archivo',sans-serif; font-weight:800; font-size:1.7rem; color:var(--navy);
}
.chip-bungkus{display:flex; flex-wrap:wrap; gap:8px; margin-top:14px;}
.chip{
  background:rgba(11,31,58,.10); border-radius:999px; padding:4px 12px;
  font-size:.84rem; color:var(--navy);
}
.chip b{font-weight:700;}
.saran{
  background:var(--putih); border:1px solid var(--line); border-left:6px solid var(--navy);
  border-radius:8px; padding:12px 16px; margin:12px 0 4px; color:var(--ink);
}

/* ---- Tabel (diganti HTML supaya warnanya seragam) */
.tabel-bungkus{overflow-x:auto; border:1px solid var(--line); border-radius:10px; background:#fff;}
.tabel{width:100%; border-collapse:collapse; font-size:.92rem;}
.tabel th{
  background:var(--navy); color:#fff !important; padding:9px 12px; font-weight:600;
  text-align:left !important; white-space:nowrap;
}
.tabel td{padding:8px 12px; border-bottom:1px solid #E2E8F0; color:var(--ink);}
.tabel tbody tr:nth-child(even){background:#F6F8FB;}
.tabel tbody tr:last-child td{border-bottom:0;}

/* ---- Kartu segmen */
.kartu-grid{display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:12px; margin-top:14px;}
.kartu{
  background:var(--putih); border:1px solid var(--line); border-radius:10px;
  padding:14px 16px;
}
.kartu.terpilih{border:2px solid var(--navy); box-shadow:inset 0 5px 0 var(--tag);}
.kartu-judul{font-family:'Archivo',sans-serif; font-weight:700; color:var(--navy);}
.kartu-jumlah{color:var(--steel); font-size:.88rem; margin:2px 0 6px;}
.kartu-saran{color:var(--ink); font-size:.9rem; line-height:1.45;}
.badge{
  display:inline-block; background:var(--tag); color:var(--navy); border-radius:4px;
  font-size:.75rem; font-weight:700; padding:1px 8px; margin-left:8px;
}
.catatan{
  background:#fff; border:1px dashed var(--steel); border-radius:8px;
  padding:12px 16px; margin-top:18px; color:var(--ink); font-size:.92rem;
}
.kosong{
  background:#fff; border:1px dashed var(--line); border-radius:10px;
  padding:16px 20px; color:var(--steel); margin-top:12px;
}
"""
st.markdown('<style>' + CSS + '</style>', unsafe_allow_html=True)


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

# [PERUBAHAN TAMPILAN] Pengelompokan isian seperti lembar spesifikasi di toko.
# Ini hanya mengatur tempat tampil. Nilai tetap disimpan per nama kolom, dan
# urutan untuk model tetap dari fitur.pkl (lihat baris pd.DataFrame di bawah).
KELOMPOK = [
    ('Layar dan bobot', ['Inches', 'Weight_kg']),
    ('Performa', ['CPU_GHz', 'Ram_GB']),
    ('Penyimpanan', ['Storage_GB', 'Has_SSD', 'Has_HDD']),
    ('Fitur layar', ['Touchscreen', 'IPS']),
    ('Harga', ['Price_euros']),
]


def teks_nilai(f, v):
    """[TAMPILAN] Nilai ditulis untuk manusia: Ya/Tidak atau angka rapi."""
    if f in FITUR_BINER:
        return 'Ya' if v == 1 else 'Tidak'
    return f'{v:g}'


def tabel_html(df, index=False):
    """[TAMPILAN] Tabel HTML bergaya toko; isi angkanya tidak diubah."""
    isi = df.to_html(index=index, border=0, classes='tabel', escape=True,
                     float_format=lambda x: f'{x:.2f}')
    return '<div class="tabel-bungkus">' + isi.replace('\n', '') + '</div>'


def buat_input(f, wadah):
    """Membuat satu isian di kolom `wadah` dan mengembalikan nilainya.
    Aturan tiap fitur sama seperti sebelumnya (Ya/Tidak, pilihan, angka)."""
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
        return int(wadah.selectbox(
            m['label'],
            options=[1, 0],
            index=0 if int(m['awal']) == 1 else 1,
            format_func=lambda x: 'Ya' if x == 1 else 'Tidak',
            help='Pilih Ya atau Tidak. Ya dikirim ke model sebagai 1, '
                 'Tidak dikirim sebagai 0.',
        ))
    judul = f"{m['label']} ({m['satuan']})" if m['satuan'] else m['label']
    # [PERUBAHAN] Ukuran layar, RAM, prosesor, dan Storage memakai daftar
    # pilihan sesuai data.
    if f in PILIHAN_DISKRIT:
        opsi = PILIHAN_DISKRIT[f]
        # Pilihan awal = nilai awal lama; jika tidak ada di daftar, dipakai
        # nilai yang paling dekat.
        awal = min(opsi, key=lambda v: abs(v - m['awal']))
        # float() agar tipe angka sama seperti sebelumnya saat masuk
        # ke scaler dan model K-Means (nilainya tidak berubah).
        return float(wadah.selectbox(
            judul,
            options=opsi,
            index=opsi.index(awal),
            help='Pilih salah satu nilai yang ada pada data pelatihan.',
        ))
    # Fitur angka kontinu (berat dan harga) tetap kotak angka.
    # Langkah mengikuti data untuk berat dan harga (lihat LANGKAH_ANGKA).
    langkah = LANGKAH_ANGKA.get(
        f, max((m['maks'] - m['min']) / 100, 0.001))
    return wadah.number_input(
        judul,
        min_value=float(m['min']),
        max_value=float(m['maks']),
        value=float(m['awal']),
        step=float(langkah),
        format='%.2f',
        help=f"Rentang pada data pelatihan: {m['min']:,.2f} "
             f"sampai {m['maks']:,.2f}",
    )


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

# [PERUBAHAN TAMPILAN] Judul halaman dibuat seperti papan nama toko.
# Angka pada papan diambil dari segmen.json, bukan ditulis manual.
st.markdown(
    '<div class="hero"><div class="hero-teks">'
    '<div class="hero-judul">Segmentasi Laptop Berdasarkan Spesifikasi</div>'
    '<p class="hero-isi">Isi spesifikasi <b>satu</b> laptop. Aplikasi akan '
    'menunjukkan segmen mana yang paling mirip dengan pola itu, ciri khas '
    'segmen tersebut, dan posisi nilai yang Anda isi dibanding rata-rata '
    'seluruh laptop.</p></div>'
    '<div class="hero-angka">'
    f"<div><strong>{info['jumlah_baris']:,}</strong><span>laptop di data</span></div>"
    f"<div><strong>{info['k']}</strong><span>segmen</span></div>"
    f"<div><strong>{len(fitur)}</strong><span>spesifikasi dinilai</span></div>"
    '</div></div>',
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------- form
nilai = {}
with st.form('satu_kasus'):
    st.subheader('Spesifikasi satu laptop')
    # Fitur yang belum masuk kelompok mana pun tetap ditampilkan (pengaman),
    # sehingga tidak ada fitur model yang hilang dari formulir.
    terdaftar = {f for _, daftar in KELOMPOK for f in daftar}
    sisa = [f for f in fitur if f not in terdaftar]
    for judul_grup, daftar in KELOMPOK + ([('Lainnya', sisa)] if sisa else []):
        daftar = [f for f in daftar if f in fitur]
        if not daftar:
            continue
        st.markdown(f'<div class="grup">{escape(judul_grup)}</div>',
                    unsafe_allow_html=True)
        kolom = st.columns(3)
        for j, f in enumerate(daftar):
            nilai[f] = buat_input(f, kolom[j % 3])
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

    # [PERUBAHAN TAMPILAN] Hasil ditampilkan sebagai label harga toko.
    # Isinya tetap sama: nomor dan nama segmen hasil model, ditambah ringkasan
    # spesifikasi yang diisi pengguna.
    chip = ''.join(
        f"<span class='chip'>{escape(MASUKAN[f]['label'])}: "
        f"<b>{escape(teks_nilai(f, nilai[f]))}"
        f"{' ' + escape(MASUKAN[f]['satuan']) if (f not in FITUR_BINER and MASUKAN[f]['satuan']) else ''}"
        f"</b></span>"
        for f in fitur if f != 'Price_euros')
    harga = ''
    if 'Price_euros' in nilai:
        angka = f"{nilai['Price_euros']:,.0f}".replace(',', '.')
        harga = ('<div class="label-harga-isi"><small>Harga yang Anda isi</small>'
                 f'<strong>€ {angka}</strong></div>')
    st.markdown(
        '<div class="label-harga"><div class="label-atas"><div>'
        f'<div class="label-segmen">Segmen {klaster}</div>'
        f'<div class="label-nama">{escape(NAMA[str(klaster)])}</div></div>'
        f'{harga}</div><div class="chip-bungkus">{chip}</div></div>',
        unsafe_allow_html=True,
    )

    saran = TINDAKAN.get(str(klaster), '')
    if saran:
        st.markdown(f'<div class="saran"><b>Saran tindakan:</b> '
                    f'{escape(saran)}</div>', unsafe_allow_html=True)

    kiri, kanan = st.columns(2)

    with kiri:
        st.subheader('Ciri khas segmen ini')
        st.caption('Simpangan rata-rata segmen terhadap rata-rata seluruh '
                   'laptop, dalam satuan simpangan baku.')
        ciri = PROFIL[str(klaster)].sort_values(key=abs, ascending=False).head(6)
        st.markdown(tabel_html(pd.DataFrame({
            'Ciri': [MASUKAN[f]['label'] for f in ciri.index],
            'Simpangan': ciri.to_numpy().round(2),
            'Arah': ['di atas rata-rata' if v > 0 else 'di bawah rata-rata'
                     for v in ciri],
        })), unsafe_allow_html=True)

    with kanan:
        st.subheader('Posisi nilai yang Anda isi')
        st.caption('Berapa simpangan baku nilai Anda dari rata-rata '
                   'seluruh laptop.')
        posisi = []
        for f in fitur:
            m = MASUKAN[f]
            z = (nilai[f] - m['rata']) / m['sd'] if m['sd'] else 0.0
            # [TAMPILAN] Nilai biner ditulis Ya/Tidak agar mudah dibaca.
            posisi.append({'Ciri': m['label'], 'Nilai': teks_nilai(f, nilai[f]),
                           'Simpangan': round(z, 2)})
        pos = pd.DataFrame(posisi)
        pos = pos.reindex(pos['Simpangan'].abs().sort_values(
            ascending=False).index).head(6)
        st.markdown(tabel_html(pos), unsafe_allow_html=True)

    st.subheader('Seluruh segmen')
    st.caption('Kolom yang sedang terpilih ditandai pada judulnya.')
    tampil = PROFIL.copy()
    tampil.index = [MASUKAN[f]['label'] for f in tampil.index]
    tampil.columns = [f'Segmen {c}' + (' (terpilih)' if int(c) == klaster else '')
                      for c in tampil.columns]
    st.markdown(tabel_html(tampil, index=True), unsafe_allow_html=True)

    # [PERUBAHAN TAMPILAN] Daftar segmen dibuat seperti kartu etalase.
    kartu = ''
    for nomor, nm in NAMA.items():
        jml = info['jumlah_anggota'][nomor]
        terpilih = int(nomor) == klaster
        kartu += (
            f"<div class='kartu{' terpilih' if terpilih else ''}'>"
            f"<div class='kartu-judul'>Segmen {escape(str(nomor))} — {escape(nm)}"
            f"{'<span class=badge>Hasil Anda</span>' if terpilih else ''}</div>"
            f"<div class='kartu-jumlah'>{jml:,} laptop "
            f"({jml / info['jumlah_baris'] * 100:.1f}% dari data pelatihan)</div>"
        )
        if TINDAKAN.get(nomor):
            kartu += (f"<div class='kartu-saran'>Saran tindakan: "
                      f"{escape(TINDAKAN[nomor])}</div>")
        kartu += '</div>'
    st.markdown(f'<div class="kartu-grid">{kartu}</div>', unsafe_allow_html=True)

    st.markdown(f"<div class='catatan'>{escape(info['keterbatasan'])}</div>",
                unsafe_allow_html=True)
else:
    st.markdown("<div class='kosong'>Isi formulir di atas, lalu tekan tombol "
                "untuk melihat hasilnya.</div>", unsafe_allow_html=True)
