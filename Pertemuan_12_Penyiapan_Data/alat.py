
import json, os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42
RENTANG_K = range(2, 11)
BERKAS_BERSIH = 'data/data_bersih.csv'
FOLDER_HASIL = 'data/hasil_varian'

def muat_bersih(fitur=None):
    df = pd.read_csv(BERKAS_BERSIH)
    df = df.select_dtypes(include=['number', 'bool'])
    if 'laptop_ID' in df.columns:
        df = df.drop(columns=['laptop_ID'])
    return df[fitur] if fitur else df

def skalakan(df):
    kolom_boolean = set(df.select_dtypes(include='bool').columns)
    transformers = [
        (
            f'fitur_{i}',
            'passthrough' if kolom in kolom_boolean else StandardScaler(),
            [kolom],
        )
        for i, kolom in enumerate(df.columns)
    ]
    sc = ColumnTransformer(transformers, remainder='drop')
    return sc.fit_transform(df), sc

def jalankan_k(X_scaled, rentang=RENTANG_K):
    baris = []
    for k in rentang:
        km = KMeans(n_clusters=k, init='k-means++', n_init=20, random_state=SEED)
        lab = km.fit_predict(X_scaled)
        baris.append({
            'k': k,
            'inertia': float(km.inertia_),
            'silhouette': float(silhouette_score(X_scaled, lab)),
            'davies_bouldin': float(davies_bouldin_score(X_scaled, lab)),
            'calinski_harabasz': float(calinski_harabasz_score(X_scaled, lab)),
        })
    return pd.DataFrame(baris)

def titik_siku(ks, inertia):
    x = np.asarray(ks, dtype=float)
    y = np.asarray(inertia, dtype=float)
    x_n = (x - x.min()) / (x.max() - x.min())
    y_n = (y - y.min()) / (y.max() - y.min())
    x1, y1, x2, y2 = x_n[0], y_n[0], x_n[-1], y_n[-1]
    jarak = np.abs((y2 - y1) * x_n - (x2 - x1) * y_n + x2 * y1 - y2 * x1)
    jarak /= np.hypot(y2 - y1, x2 - x1)
    return int(x[int(np.argmax(jarak))])

def simpan_hasil(nomor, isi):
    os.makedirs(FOLDER_HASIL, exist_ok=True)
    jalur = f'{FOLDER_HASIL}/varian{nomor}.json'
    with open(jalur, 'w', encoding='utf-8') as f:
        json.dump(isi, f, indent=2, ensure_ascii=False)
    return jalur
