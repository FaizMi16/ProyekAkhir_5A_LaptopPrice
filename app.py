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

import html
import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Segmentasi Laptop K-Means', page_icon='💻',
                   layout='wide')

# [UI] Gaya tampilan. Warna dasar dan teks mengikuti tema Streamlit (terang
# atau gelap), jadi tampilan tetap nyaman di kedua mode. Hanya ada dua warna
# aksen yang bermakna: biru = di atas rata-rata, oranye = di bawah rata-rata.
# Bagian ini hanya mengatur tampilan dan tidak menyentuh model.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3,
.stApp h4, .stApp button { font-family: 'Manrope', system-ui, sans-serif; }
.block-container { max-width: 1180px; padding-top: 2.2rem; }
.stApp h1 { font-weight: 800; letter-spacing: -0.02em; margin-bottom: .2rem; }
.sub-judul { font-size: 1.05rem; opacity: .75; max-width: 64ch;
             line-height: 1.55; margin-bottom: 1.4rem; }
.kelompok { font-weight: 700; font-size: 1.05rem; margin: .1rem 0 .35rem; }
.kelompok-ket { font-size: .85rem; opacity: .65; margin-bottom: .6rem; }
.hasil-kartu { border: 1px solid rgba(128,128,128,.3);
               border-left: 6px solid #3E7BFA; border-radius: 12px;
               padding: 1.1rem 1.4rem; background: rgba(62,123,250,.07);
               margin: .4rem 0 1.4rem; }
.hasil-kartu .kecil { font-size: .85rem; opacity: .7; }
.hasil-kartu .judul { font-size: 1.7rem; font-weight: 800; line-height: 1.25;
                      margin: .2rem 0 .3rem; letter-spacing: -0.01em; }
.hasil-kartu .meta { font-size: .95rem; opacity: .8; margin-bottom: .7rem; }
.chip-bungkus { display: flex; flex-wrap: wrap; gap: 6px; margin: 0 0 .8rem; }
.chip { background: rgba(128,128,128,.16); border-radius: 999px;
        padding: .15rem .7rem; font-size: .82rem; }
.chip b { font-weight: 700; }
.hasil-kartu .saran { font-size: 1rem; line-height: 1.55; max-width: 80ch; }
.panel-judul { font-weight: 700; font-size: 1.15rem; margin: 0 0 .15rem; }
.panel-ket { font-size: .85rem; opacity: .7; margin-bottom: .6rem;
             line-height: 1.45; }
.bar-baris { display: grid; grid-template-columns: minmax(130px, 1.2fr) 2fr 64px;
             gap: .7rem; align-items: center; padding: .38rem 0;
             border-bottom: 1px solid rgba(128,128,128,.15); }
.bar-label { font-weight: 600; font-size: .95rem; line-height: 1.25; }
.bar-sub { font-weight: 400; font-size: .8rem; opacity: .65; }
.bar-jalur { position: relative; height: 10px; border-radius: 6px;
             background: rgba(128,128,128,.18); }
.bar-jalur::after { content: ''; position: absolute; left: 50%; top: -4px;
                    bottom: -4px; width: 2px; background: rgba(128,128,128,.7); }
.bar-isi { position: absolute; top: 0; bottom: 0; border-radius: 6px; }
.bar-isi.atas { background: #3E7BFA; left: 50%; }
.bar-isi.bawah { background: #F08C3A; right: 50%; }
.bar-angka { text-align: right; font-weight: 700; font-size: .95rem;
             font-variant-numeric: tabular-nums; }
.bar-angka.atas { color: #3E7BFA; }
.bar-angka.bawah { color: #F08C3A; }
.seg-kartu { border: 1px solid rgba(128,128,128,.3); border-radius: 12px;
             padding: .9rem 1rem; height: 100%; }
.seg-kartu.terpilih { border: 2px solid #3E7BFA;
                      background: rgba(62,123,250,.07); }
.seg-kartu .seg-no { font-size: .8rem; font-weight: 700; }
.seg-no-teks { opacity: .7; }
.seg-kartu .seg-nama { font-weight: 700; font-size: 1rem; line-height: 1.3;
                       margin: .15rem 0 .5rem; }
.seg-kartu .seg-jml { font-size: .85rem; opacity: .8; }
.seg-jalur { height: 6px; border-radius: 4px; margin: .35rem 0 .6rem;
             background: rgba(128,128,128,.18); overflow: hidden; }
.seg-jalur > div { height: 100%; background: #3E7BFA; border-radius: 4px; }
.seg-kartu .seg-saran { font-size: .85rem; line-height: 1.45; opacity: .85; }
.seg-badge { display: inline-block; font-size: .72rem; font-weight: 700;
             padding: .1rem .5rem; border-radius: 10px; background: #3E7BFA;
             color: #fff; margin-left: .4rem; }
.kosong { border: 1px dashed rgba(128,128,128,.45); border-radius: 12px;
          padding: 1.3rem 1.4rem; opacity: .85; line-height: 1.55; }
@media (max-width: 640px) {
  .bar-baris { grid-template-columns: 1fr 60px; }
  .bar-jalur { grid-column: 1 / -1; order: 3; }
}
</style>
""", unsafe_allow_html=True)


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

# [UI] Pengelompokan kolom formulir menurut cara orang menilai laptop. Ini
# hanya mengatur tata letak. Urutan fitur untuk model tetap diambil dari
# fitur.pkl pada bagian prediksi, bukan dari urutan tampilan ini.
KELOMPOK = [
    ('Layar', 'Ukuran dan jenis panel', ['Inches', 'Touchscreen', 'IPS']),
    ('Performa dan bodi', 'Kemampuan dan bobot',
     ['CPU_GHz', 'Ram_GB', 'Weight_kg']),
    ('Penyimpanan dan harga', 'Kapasitas, jenis, dan harga',
     ['Storage_GB', 'Has_SSD', 'Has_HDD', 'Price_euros']),
]
# Pengaman: fitur yang belum masuk kelompok mana pun ditaruh di kelompok
# terakhir, supaya tidak ada fitur model yang hilang dari formulir.
_sudah = {f for _, _, daftar in KELOMPOK for f in daftar}
KELOMPOK[-1][2].extend(f for f in fitur if f not in _sudah)


# ------------------------------------------------------------ pembantu UI
def angka(v, maks_desimal=2):
    """Format angka gaya Indonesia: 1.024 dan 15,6 (tanpa nol yang sia-sia)."""
    s = f'{v:,.{maks_desimal}f}'
    if '.' in s:
        s = s.rstrip('0').rstrip('.')
    return s.replace(',', '_').replace('.', ',').replace('_', '.')


def tampil_nilai(f, v):
    """Nilai yang mudah dibaca pengguna: Ya/Tidak untuk fitur biner."""
    if f in FITUR_BINER:
        return 'Ya' if int(v) == 1 else 'Tidak'
    satuan = MASUKAN[f]['satuan']
    return f'{angka(v)} {satuan}' if satuan else angka(v)


def baris_bar(label, z, sub=''):
    """Satu baris batang divergen. Garis tengah = rata-rata seluruh laptop."""
    arah = 'atas' if z >= 0 else 'bawah'
    lebar = min(abs(z) / 3, 1) * 50          # 3 simpangan baku = ujung batang
    teks = f'{z:+.2f}'.replace('.', ',').replace('-', '\u2212')
    sub_html = f'<div class="bar-sub">{html.escape(sub)}</div>' if sub else ''
    return (
        '<div class="bar-baris">'
        f'<div class="bar-label">{html.escape(label)}{sub_html}</div>'
        f'<div class="bar-jalur"><div class="bar-isi {arah}" '
        f'style="width:{lebar:.1f}%"></div></div>'
        f'<div class="bar-angka {arah}">{teks}</div>'
        '</div>'
    )


def buat_input(f, wadah):
    """Membuat satu input sesuai jenis fitur dan mengembalikan nilainya."""
    m = MASUKAN[f]
    judul = f"{m['label']} ({m['satuan']})" if m['satuan'] else m['label']

    # [PERUBAHAN] Fitur biner memakai pilihan Ya/Tidak, bukan angka
    # desimal. Sebelumnya pengguna bisa mengisi 0,06 atau 0,96 padahal
    # SSD, HDD, layar sentuh, dan IPS hanya punya dua kondisi.
    if f in FITUR_BINER:
        # Pilihan yang disimpan adalah 1 (Ya) dan 0 (Tidak), sama seperti
        # nilai pada dataset saat K-Means dilatih. Nilainya berupa integer,
        # sehingga langsung cocok dengan scaler dan model.
        # [UI] Ditampilkan sebagai tombol radio sejajar agar dua pilihan
        # terlihat sekaligus tanpa perlu membuka dropdown.
        return int(wadah.radio(
            m['label'],
            options=[1, 0],
            index=0 if int(m['awal']) == 1 else 1,
            format_func=lambda x: 'Ya' if x == 1 else 'Tidak',
            horizontal=True,
            help='Pilih Ya atau Tidak. Ya dikirim ke model sebagai 1, '
                 'Tidak dikirim sebagai 0.',
        ))

    # [PERUBAHAN] Ukuran layar, RAM, CPU, dan Storage memakai daftar pilihan
    # sesuai data.
    if f in PILIHAN_DISKRIT:
        opsi = PILIHAN_DISKRIT[f]
        # Pilihan awal = nilai awal lama; jika tidak ada di daftar, dipakai
        # nilai yang paling dekat.
        awal = min(opsi, key=lambda v: abs(v - m['awal']))
        # float() agar tipe angka sama seperti sebelumnya saat masuk ke
        # scaler dan model K-Means (nilainya tidak berubah).
        return float(wadah.selectbox(
            judul,
            options=opsi,
            index=opsi.index(awal),
            format_func=angka,
            help='Pilih salah satu nilai yang ada pada data pelatihan.',
        ))

    # Fitur angka kontinu (berat dan harga) tetap kotak angka.
    # Langkah mengikuti data untuk berat dan harga (lihat LANGKAH_ANGKA).
    langkah = LANGKAH_ANGKA.get(f, max((m['maks'] - m['min']) / 100, 0.001))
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

st.title('Segmentasi Laptop Berdasarkan Spesifikasi')
st.markdown(
    '<div class="sub-judul">Isi spesifikasi <b>satu</b> laptop. Aplikasi '
    'menunjukkan segmen yang paling mirip, ciri khas segmen itu, dan posisi '
    'nilai Anda dibanding rata-rata seluruh laptop.</div>',
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------- form
with st.form('satu_kasus', border=False):
    kolom = st.columns(len(KELOMPOK), gap='medium')
    nilai = {}
    for kol, (nama_kel, ket_kel, daftar) in zip(kolom, KELOMPOK):
        kotak = kol.container(border=True)
        kotak.markdown(f'<div class="kelompok">{nama_kel}</div>'
                       f'<div class="kelompok-ket">{ket_kel}</div>',
                       unsafe_allow_html=True)
        for f in daftar:
            nilai[f] = buat_input(f, kotak)
    kirim = st.form_submit_button('Tentukan segmen', type='primary')

# ------------------------------------------------------------------ hasil
if kirim:
    # [PERUBAHAN] Pengaman: pastikan keempat fitur biner benar-benar 0 atau 1
    # (integer) sebelum masuk ke scaler dan model K-Means.
    for f in FITUR_BINER & set(fitur):
        assert nilai[f] in (0, 1), f'{f} harus 0 atau 1'
    X = pd.DataFrame([nilai])[fitur]      # urutan kolom dari fitur.pkl
    X_skala = scaler.transform(X)         # transform, BUKAN fit_transform
    klaster = int(model.predict(X_skala)[0])

    # [UI] Kartu hasil: segmen, jumlah anggota, dan saran tindakan.
    jml_k = info['jumlah_anggota'][str(klaster)]
    saran = TINDAKAN.get(str(klaster), '')
    # [UI] Ringkasan spesifikasi yang diisi pengguna, ditulis apa adanya
    # (Ya/Tidak untuk fitur biner), supaya mudah dicek ulang.
    chip_html = '<div class="chip-bungkus">' + ''.join(
        f'<span class="chip">{html.escape(MASUKAN[f]["label"])}: '
        f'<b>{html.escape(tampil_nilai(f, nilai[f]))}</b></span>'
        for f in fitur) + '</div>'
    saran_html = (f'<div class="saran"><b>Saran tindakan:</b> '
                  f'{html.escape(saran)}</div>') if saran else ''
    st.markdown(
        '<div class="hasil-kartu">'
        '<div class="kecil">Segmen yang paling mirip dengan spesifikasi Anda</div>'
        f'<div class="judul">Segmen {klaster} \u2014 {html.escape(NAMA[str(klaster)])}</div>'
        f'<div class="meta">{jml_k:,} laptop '
        f'({jml_k / info["jumlah_baris"] * 100:.1f}% dari data pelatihan)</div>'
        f'{chip_html}{saran_html}</div>',
        unsafe_allow_html=True,
    )

    kiri, kanan = st.columns(2, gap='large')

    with kiri:
        st.markdown(
            '<div class="panel-judul">Ciri khas segmen ini</div>'
            '<div class="panel-ket">Seberapa jauh rata-rata segmen dari '
            'rata-rata seluruh laptop, dalam satuan simpangan baku. Garis '
            'tengah adalah rata-rata; biru di kanan berarti di atas, oranye '
            'di kiri berarti di bawah.</div>',
            unsafe_allow_html=True,
        )
        ciri = PROFIL[str(klaster)].sort_values(key=abs, ascending=False).head(6)
        st.markdown(''.join(
            baris_bar(MASUKAN[f]['label'], float(v),
                      'di atas rata-rata' if v > 0 else 'di bawah rata-rata')
            for f, v in ciri.items()), unsafe_allow_html=True)

    with kanan:
        st.markdown(
            '<div class="panel-judul">Posisi nilai yang Anda isi</div>'
            '<div class="panel-ket">Berapa simpangan baku nilai Anda dari '
            'rata-rata seluruh laptop. Enam nilai yang paling menyimpang '
            'ditampilkan.</div>',
            unsafe_allow_html=True,
        )
        posisi = []
        for f in fitur:
            m = MASUKAN[f]
            z = (nilai[f] - m['rata']) / m['sd'] if m['sd'] else 0.0
            posisi.append((m['label'], tampil_nilai(f, nilai[f]), round(z, 2)))
        posisi.sort(key=lambda p: abs(p[2]), reverse=True)
        st.markdown(''.join(baris_bar(lb, z, nv) for lb, nv, z in posisi[:6]),
                    unsafe_allow_html=True)

    st.subheader('Seluruh segmen')
    st.caption('Segmen yang terpilih ditandai dengan garis biru.')
    kartu = st.columns(len(NAMA), gap='small')
    for kol, (nomor, nm) in zip(kartu, NAMA.items()):
        jml = info['jumlah_anggota'][nomor]
        persen = jml / info['jumlah_baris'] * 100
        terpilih = int(nomor) == klaster
        badge = '<span class="seg-badge">Terpilih</span>' if terpilih else ''
        saran_k = TINDAKAN.get(nomor, '')
        saran_k_html = (f'<div class="seg-saran">{html.escape(saran_k)}</div>'
                        if saran_k else '')
        kol.markdown(
            f'<div class="seg-kartu{" terpilih" if terpilih else ""}">'
            f'<div class="seg-no"><span class="seg-no-teks">Segmen {nomor}</span>{badge}</div>'
            f'<div class="seg-nama">{html.escape(nm)}</div>'
            f'<div class="seg-jml">{jml:,} laptop ({persen:.1f}%)</div>'
            f'<div class="seg-jalur"><div style="width:{persen:.1f}%"></div></div>'
            f'{saran_k_html}</div>',
            unsafe_allow_html=True,
        )

    # Tabel profil lengkap tetap tersedia, dilipat agar halaman tidak padat.
    with st.expander('Profil lengkap tiap segmen (simpangan baku)'):
        tampil = PROFIL.copy()
        tampil.index = [MASUKAN[f]['label'] for f in tampil.index]
        tampil.columns = [f'Segmen {c}' + (' (terpilih)' if int(c) == klaster else '')
                          for c in tampil.columns]
        st.dataframe(tampil)

    st.info(info['keterbatasan'])
else:
    # [UI] Keadaan awal: jelaskan apa yang harus dilakukan berikutnya.
    st.markdown(
        '<div class="kosong">Hasil akan tampil di sini. Atur spesifikasi '
        'laptop pada formulir di atas, lalu tekan <b>Tentukan segmen</b>.'
        '</div>',
        unsafe_allow_html=True,
    )
