import streamlit as st
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Analisa Gempa Pulau Jawa", layout="wide")
st.title("Analisa Gempa Pulau Jawa")
st.caption("K-Means, Convex Hull Divide & Conquer, Zonasi Gempa Susulan, dan Graph Coloring")

BASE_DIR = Path(__file__).parent
def cari_csv():
    kandidat = sorted((BASE_DIR / "data").glob("*.csv")) + sorted(BASE_DIR.glob("*.csv"))
    if not kandidat:
        st.error("File CSV tidak ditemukan. Pastikan ada file .csv di folder data/ pada repositori GitHub.")
        st.stop()
    return kandidat[0]


CSV_PATH = cari_csv()

LAT_MIN, LAT_MAX = -9.0, -5.5
LON_MIN, LON_MAX = 105.0, 115.0


# LOAD DATA & PRE PROCESSING
@st.cache_data
def load_data():
    df = pd.read_csv(CSV_PATH)
    df_jawa = df[
        (df["lat"] >= LAT_MIN) & (df["lat"] <= LAT_MAX) &
        (df["lon"] >= LON_MIN) & (df["lon"] <= LON_MAX)
    ].copy()
    df_jawa = df_jawa.dropna(subset=["lat", "lon", "mag"]).reset_index(drop=True)
    return df, df_jawa


# K-MEANS
class KMeansClustering:
    def __init__(self, data_titik, k=20, random_state=42):
        self.data_titik = data_titik
        self.k = k
        self.random_state = random_state
        self.model = KMeans(n_clusters=self.k, random_state=self.random_state, n_init=10)
        self.centroids = None

    def running_kmeans(self):
        koordinat = self.data_titik[["lon", "lat"]].values
        hasil = self.data_titik.copy()
        hasil["cluster"] = self.model.fit_predict(koordinat)
        self.centroids = self.model.cluster_centers_
        return hasil, self.centroids

    def search_k_optimal(self, k_range):
        koor = self.data_titik[["lon", "lat"]].values
        daftar_inertia = []
        daftar_silhouette = []
        for k in k_range:
            model_k = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            label_cluster = model_k.fit_predict(koor)
            inertia_k = model_k.inertia_
            if k > 1:
                silhouette_k = silhouette_score(koor, label_cluster)
            else:
                silhouette_k = None
            daftar_inertia.append(inertia_k)
            daftar_silhouette.append(silhouette_k)
        return daftar_inertia, daftar_silhouette


@st.cache_data
def cari_k_optimal(data, k_min, k_max):
    model = KMeansClustering(data, random_state=42)
    k_range = list(range(k_min, k_max + 1))
    inertia, silhouette = model.search_k_optimal(k_range)
    k_best = k_range[silhouette.index(max(silhouette))]
    return k_range, inertia, silhouette, k_best


@st.cache_data
def jalankan_kmeans(data, k):
    model = KMeansClustering(data, k=k, random_state=42)
    hasil, centroids = model.running_kmeans()
    return hasil, centroids


# CONVEX HULL DIVIDE & CONQUER
def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def hull_dasar(pts):
    pts = sorted(set(pts))
    if len(pts) <= 2:
        return pts
    bawah, atas = [], []
    for p in pts:
        while len(bawah) >= 2 and cross(bawah[-2], bawah[-1], p) <= 0:
            bawah.pop()
        bawah.append(p)
    for p in reversed(pts):
        while len(atas) >= 2 and cross(atas[-2], atas[-1], p) <= 0:
            atas.pop()
        atas.append(p)
    return bawah[:-1] + atas[:-1]


def tangen(L, R, atas):
    i = max(range(len(L)), key=lambda k: L[k])
    j = min(range(len(R)), key=lambda k: R[k])
    nL, nR = len(L), len(R)
    berubah = True
    while berubah:
        berubah = False
        if atas:
            while cross(R[j], L[i], L[(i + 1) % nL]) < 0:
                i = (i + 1) % nL
                berubah = True
            while cross(L[i], R[j], R[(j - 1) % nR]) > 0:
                j = (j - 1) % nR
                berubah = True
        else:
            while cross(L[i], R[j], R[(j + 1) % nR]) < 0:
                j = (j + 1) % nR
                berubah = True
            while cross(R[j], L[i], L[(i - 1) % nL]) > 0:
                i = (i - 1) % nL
                berubah = True
    return i, j


def jalur(poly, awal, akhir):
    hasil, k = [poly[awal]], awal
    while k != akhir:
        k = (k + 1) % len(poly)
        hasil.append(poly[k])
    return hasil


def gabung(L, R):
    if len(L) < 3 or len(R) < 3:
        return hull_dasar(L + R)
    il, jl = tangen(L, R, atas=False)
    iu, ju = tangen(L, R, atas=True)
    return hull_dasar(jalur(L, iu, il) + jalur(R, jl, ju))


def convex_hull_dc(titik):
    pts = sorted(set(map(tuple, titik)))

    def rekursi(p):
        if len(p) <= 3:
            return hull_dasar(p)
        mid = len(p) // 2
        return gabung(rekursi(p[:mid]), rekursi(p[mid:]))

    return rekursi(pts)


def luas_poligon(poly):
    if len(poly) < 3:
        return 0.0
    s = sum(poly[i][0] * poly[(i + 1) % len(poly)][1] -
            poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly)))
    return abs(s) / 2.0


# ZONASI GEMPA SUSULAN (SeismicZoneClassifier)
class SeismicZoneClassifier:
    def __init__(self, radius_oranye_km=50.0, radius_kuning_km=150.0, toleransi_foreshock=0.5):
        self.radius_oranye_km = radius_oranye_km
        self.radius_kuning_km = radius_kuning_km
        self.toleransi_foreshock = toleransi_foreshock
        self.ringkasan = []

    def haversine_km(self, lon1, lat1, lon2, lat2):
        R = 6371.0
        lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        return 2 * R * np.arcsin(np.sqrt(a))

    def waktu(self, d):
        return pd.to_datetime(d["tgl"].astype(str) + " " + d["ot"].astype(str), errors="coerce")

    def process_cluster(self, df_cluster, id_cluster):
        d = df_cluster.copy()
        d["waktu"] = self.waktu(d)
        d = d.sort_values("waktu").reset_index(drop=True)

        idx_mainshock = d["mag"].idxmax()
        mainshock = d.loc[idx_mainshock]

        before_mainshock = d.index < idx_mainshock
        magnitudo_detect = d["mag"] >= (mainshock["mag"] - self.toleransi_foreshock)

        d["peran"] = "aftershock"
        d.loc[before_mainshock & magnitudo_detect, "peran"] = "foreshock"
        d.loc[idx_mainshock, "peran"] = "mainshock"

        d["jarak_km"] = self.haversine_km(d["lon"].values, d["lat"].values,
                                          mainshock["lon"], mainshock["lat"])

        is_aftershock = d["peran"] == "aftershock"
        syarat_oranye = is_aftershock & (d["jarak_km"] <= self.radius_oranye_km)
        syarat_kuning = is_aftershock & (d["jarak_km"].between(
            self.radius_oranye_km, self.radius_kuning_km, inclusive="right"))

        d["zona"] = "luar"
        d.loc[d["peran"] == "mainshock", "zona"] = "merah"
        d.loc[syarat_oranye, "zona"] = "oranye"
        d.loc[syarat_kuning, "zona"] = "kuning"

        d["cluster"] = id_cluster

        aftershock_only = d[is_aftershock]
        if len(aftershock_only) > 0:
            gap_bath = mainshock["mag"] - aftershock_only["mag"].max()
            persen_dekat = (aftershock_only["jarak_km"] <= self.radius_oranye_km).mean() * 100
        else:
            gap_bath = None
            persen_dekat = None

        self.ringkasan.append({
            "cluster": id_cluster,
            "mainshock_mag": mainshock["mag"],
            "n_foreshock": int((d["peran"] == "foreshock").sum()),
            "n_aftershock": len(aftershock_only),
            "n_di_luar_radius": int((d["zona"] == "luar").sum()),
            "gap_bath (ideal 1.0-1.2)": gap_bath,
            "persen_dekat_50km (%)": persen_dekat,
        })
        return d

    def all_cluster(self, hasil_cluster):
        daftar_hasil = [
            self.process_cluster(hasil_cluster[hasil_cluster["cluster"] == id_cluster], id_cluster)
            for id_cluster in sorted(hasil_cluster["cluster"].unique())
        ]
        return pd.concat(daftar_hasil).reset_index(drop=True)

    def tabel_ringkasan(self):
        return pd.DataFrame(self.ringkasan)


@st.cache_data
def hitung_zona(hasil_cluster, radius_oranye, radius_kuning, toleransi):
    clf = SeismicZoneClassifier(radius_oranye, radius_kuning, toleransi)
    df_zona = clf.all_cluster(hasil_cluster)
    return df_zona, clf.tabel_ringkasan()


def gabung_dengan_mainshock(titik_zona, titik_mainshock):
    if len(titik_zona) > 0:
        return np.vstack([titik_zona, titik_mainshock])
    return titik_mainshock


@st.cache_data
def hitung_hull_zona(df_zona):
    hasil = {}
    for c in sorted(df_zona["cluster"].unique()):
        sub = df_zona[df_zona["cluster"] == c]
        titik_merah = sub[sub["zona"] == "merah"][["lon", "lat"]].to_numpy()
        titik_oranye_saja = sub[sub["zona"] == "oranye"][["lon", "lat"]].to_numpy()
        titik_semua_aftershock = sub[sub["zona"].isin(["oranye", "kuning"])][["lon", "lat"]].to_numpy()

        titik_untuk_oranye = gabung_dengan_mainshock(titik_oranye_saja, titik_merah)
        titik_untuk_kuning = gabung_dengan_mainshock(titik_semua_aftershock, titik_merah)

        hull_oranye = convex_hull_dc(titik_untuk_oranye)
        hull_kuning = convex_hull_dc(titik_untuk_kuning)

        hasil[c] = {
            "mainshock": tuple(titik_merah[0]) if len(titik_merah) > 0 else None,
            "hull_oranye": hull_oranye,
            "hull_kuning": hull_kuning,
            "luas_oranye_km2": luas_poligon(hull_oranye),
            "luas_kuning_km2": luas_poligon(hull_kuning),
        }
    return hasil


# GRAPH COLORING (Welsh-Powell)
def poligon(poly_a, poly_b):
    def ambil_sumbu(poly):
        daftar_sumbu = []
        n = len(poly)
        for i in range(n):
            titik1 = poly[i]
            titik2 = poly[(i + 1) % n]
            sumbu_x = titik2[0] - titik1[0]
            sumbu_y = titik2[1] - titik1[1]
            if sumbu_x == 0 and sumbu_y == 0:
                continue
            daftar_sumbu.append((-sumbu_y, sumbu_x))
        return daftar_sumbu

    def proyeksi(poly, sumbu):
        nilai = [sumbu[0] * t[0] + sumbu[1] * t[1] for t in poly]
        return min(nilai), max(nilai)

    semua_sumbu = ambil_sumbu(poly_a) + ambil_sumbu(poly_b)
    if not semua_sumbu:
        return False
    for sumbu in semua_sumbu:
        min_a, max_a = proyeksi(poly_a, sumbu)
        min_b, max_b = proyeksi(poly_b, sumbu)
        if max_a < min_b or max_b < min_a:
            return False
    return True


def jarak_antar_poligon(p1, p2):
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return (dx ** 2 + dy ** 2) ** 0.5


def jarak_minimum(poly_a, poly_b):
    jarak_terkecil = None
    for titik_a in poly_a:
        for titik_b in poly_b:
            jarak = jarak_antar_poligon(titik_a, titik_b)
            if jarak_terkecil is None or jarak < jarak_terkecil:
                jarak_terkecil = jarak
    return jarak_terkecil


class GraphColoringZona:
    def __init__(self, tepi=0.5):
        self.graph = {}
        self.warna = {}
        self.tepi = tepi

    def bangun_graph(self, daftar_poligon):
        id_klaster = list(daftar_poligon.keys())
        self.graph = {i: set() for i in id_klaster}

        for a in range(len(id_klaster)):
            for b in range(a + 1, len(id_klaster)):
                poly_a = daftar_poligon[id_klaster[a]]
                poly_b = daftar_poligon[id_klaster[b]]
                if len(poly_a) == 0 or len(poly_b) == 0:
                    continue
                if poligon(poly_a, poly_b) or jarak_minimum(poly_a, poly_b) <= self.tepi:
                    self.graph[id_klaster[a]].add(id_klaster[b])
                    self.graph[id_klaster[b]].add(id_klaster[a])
        return self.graph

    def welsh_powell(self):
        urutan_node = sorted(self.graph, key=lambda n: len(self.graph[n]), reverse=True)
        self.warna = {}
        for node in urutan_node:
            warna_tetangga = set()
            for tetangga in self.graph[node]:
                if tetangga in self.warna:
                    warna_tetangga.add(self.warna[tetangga])
            warna_baru = 0
            while warna_baru in warna_tetangga:
                warna_baru += 1
            self.warna[node] = warna_baru
        return self.warna

    def jumlah_warna(self):
        if len(self.warna) == 0:
            return 0
        return len(set(self.warna.values()))


@st.cache_data
def hitung_graph(hasil_zona, tepi):
    hulls_kuning = {c: info["hull_kuning"] for c, info in hasil_zona.items()}
    gcz = GraphColoringZona(tepi=tepi)
    graph = gcz.bangun_graph(hulls_kuning)
    warna = gcz.welsh_powell()
    return graph, warna


# PETA ZONA (matplotlib, tanpa cartopy)
PALET_BORDER = ["navy", "darkgreen", "purple", "black", "brown", "teal"]


def gambar_peta_zona(df_jawa, hasil_zona, warna_klaster):
    fig, ax = plt.subplots(figsize=(13, 9))
    ax.set_facecolor("#cfe6f7")

    ax.scatter(df_jawa["lon"], df_jawa["lat"], s=4, c="dimgray", alpha=0.4, zorder=1)

    warna_border_sudah_dilabel = set()
    for c, info in hasil_zona.items():
        warna_border = PALET_BORDER[warna_klaster[c] % len(PALET_BORDER)]

        hull_k = info["hull_kuning"]
        if len(hull_k) >= 3:
            xs = [p[0] for p in hull_k] + [hull_k[0][0]]
            ys = [p[1] for p in hull_k] + [hull_k[0][1]]
            ax.fill(xs, ys, color="gold", alpha=0.35, zorder=2)
            ax.plot(xs, ys, color=warna_border, linewidth=2.2, zorder=3)

        hull_o = info["hull_oranye"]
        if len(hull_o) >= 3:
            xs = [p[0] for p in hull_o] + [hull_o[0][0]]
            ys = [p[1] for p in hull_o] + [hull_o[0][1]]
            ax.fill(xs, ys, color="orange", alpha=0.55, zorder=4)
            ax.plot(xs, ys, color="darkorange", linewidth=1.3, zorder=5)

        if info["mainshock"] is not None:
            ax.scatter(*info["mainshock"], color="red", marker="*", s=260,
                       edgecolor="black", linewidth=0.8, zorder=6)

    legend_zona = [
        Patch(facecolor="gold", alpha=0.5, label="Zona Kuning (aftershock jauh, relatif aman)"),
        Patch(facecolor="orange", alpha=0.7, label="Zona Oranye (aftershock dekat, risiko tinggi)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="red", markeredgecolor="black",
               markersize=14, label="Mainshock"),
    ]
    legend_border = [
        Line2D([0], [0], color=PALET_BORDER[i % len(PALET_BORDER)], linewidth=2.2,
               label=f"Border graph-coloring {i}")
        for i in sorted(set(warna_klaster.values()))
    ]

    legend1 = ax.legend(handles=legend_zona, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                        fontsize=8, title="Arti warna isi (zona)")
    ax.add_artist(legend1)
    if legend_border:
        ax.legend(handles=legend_border, loc="upper left", bbox_to_anchor=(1.01, 0.55),
                  fontsize=8, title="Arti warna garis (graph coloring)")

    ax.set_xlim(104.5, 115.5)
    ax.set_ylim(-9.3, -5.3)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Peta Zona Risiko Gempa Susulan Pulau Jawa\n"
                 "(Isi = Oranye/Kuning, bintang = Mainshock, "
                 "garis tepi = hasil Graph Coloring antar klaster)")
    plt.tight_layout()
    return fig


# TAMPILAN STREAMLIT
df, df_jawa = load_data()

# PARAMETER TETAP (sama dengan notebook Colab)
K_MIN, K_MAX = 2, 9          # rentang pencarian k, sama dengan notebook Colab
RADIUS_ORANYE = 50.0
RADIUS_KUNING = 150.0
TOLERANSI_FORESHOCK = 0.5
TEPI_GRAPH = 0.5

k_range, daftar_inertia, daftar_silhouette, k_best = cari_k_optimal(df_jawa, K_MIN, K_MAX)
K = k_best                   # jumlah klaster = k terbaik dari silhouette
k_terbaik = K

hasil_cluster, centroids = jalankan_kmeans(df_jawa, k_terbaik)
df_zona, ringkasan_zona = hitung_zona(hasil_cluster, RADIUS_ORANYE, RADIUS_KUNING, TOLERANSI_FORESHOCK)
hasil_zona = hitung_hull_zona(df_zona)
graph_klaster, warna_klaster = hitung_graph(hasil_zona, TEPI_GRAPH)

tab_data, tab_kmeans, tab_hull, tab_zona, tab_graph = st.tabs(
    ["Data & Eksplorasi", "K-Means", "Convex Hull", "Zona Risiko", "Graph Coloring"]
)

# TAB 1: DATA
with tab_data:
    col1, col2 = st.columns(2)
    col1.metric("Jumlah data gempa seluruh Indonesia", f"{len(df):,}")
    col2.metric("Jumlah data gempa Pulau Jawa", f"{len(df_jawa):,}")

    st.subheader("Lokasi gempa berdasarkan magnitude dan depth")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=df, x="lon", y="lat", hue="mag", size="depth",
                    sizes=(20, 200), palette="gist_rainbow", alpha=0.7, ax=ax)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(title="Magnitude", bbox_to_anchor=(1.05, 1), loc="upper left")
    st.pyplot(fig)

    st.subheader("Heatmap korelasi")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="gist_rainbow", fmt=".2f", ax=ax)
    ax.set_title("Korelasi Heatmap dari data gempa")
    st.pyplot(fig)

    st.subheader("Sampel data Pulau Jawa")
    st.dataframe(df_jawa.head(100))

# TAB 2: K-MEANS
with tab_kmeans:
    st.subheader("Pencarian k optimal")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(k_range, daftar_inertia, marker="o")
    axes[0].set_title("Elbow Method (Inertia)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(alpha=0.3)

    axes[1].plot(k_range, daftar_silhouette, marker="o", color="orange")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

    st.write(f"k dengan silhouette tertinggi: **{k_best}**")
    st.write(f"k yang digunakan: **{k_terbaik}**")

    st.subheader("Jumlah titik per cluster")
    st.dataframe(hasil_cluster["cluster"].value_counts().sort_index().rename("jumlah"))

    st.subheader("Hasil klasterisasi K-Means")
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.scatterplot(data=hasil_cluster, x="lon", y="lat", hue="cluster",
                    palette="Set1", s=40, alpha=0.7, ax=ax)
    ax.scatter(centroids[:, 0], centroids[:, 1], c="black", marker="X", s=300,
               label="centroid", edgecolor="white", linewidth=1.5)
    ax.set_title(f"Klasifikasi KMeans gempa Jawa (k={k_terbaik})")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

# TAB 3: CONVEX HULL PER KLASTER
with tab_hull:
    K = k_terbaik
    hull_cluster = {}
    for c in sorted(hasil_cluster["cluster"].unique()):
        titik = hasil_cluster.loc[hasil_cluster["cluster"] == c, ["lon", "lat"]].to_numpy()
        hull_cluster[c] = convex_hull_dc(titik)

    st.subheader("Convex hull per klaster")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_facecolor("#cfe6f7")
    warna = plt.cm.tab20(np.linspace(0, 1, K))

    ax.scatter(hasil_cluster["lon"], hasil_cluster["lat"],
               c=hasil_cluster["cluster"], cmap="tab20", s=6, alpha=0.6, zorder=2)
    for c, poly in hull_cluster.items():
        if len(poly) >= 3:
            xs = [p[0] for p in poly] + [poly[0][0]]
            ys = [p[1] for p in poly] + [poly[0][1]]
            ax.plot(xs, ys, "-", color=warna[c % K], lw=2, zorder=3)
        elif len(poly) == 2:
            ax.plot([poly[0][0], poly[1][0]], [poly[0][1], poly[1][1]], "-",
                    color=warna[c % K], lw=2, zorder=3)

    ax.scatter(centroids[:, 0], centroids[:, 1], c="black", marker="X", s=250,
               edgecolor="white", linewidth=1.2, zorder=4, label="Centroid")
    ax.legend(handles=[Line2D([0], [0], marker="X", color="w", markerfacecolor="black",
                              markersize=12, label="Centroid")], loc="upper right")
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"Convex Hull Divide & Conquer per Klaster K-Means (k={K}) - Pulau Jawa")
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Luas area per klaster (derajat², planar)")
    luas = pd.DataFrame({
        "cluster": list(hull_cluster.keys()),
        "jumlah_simpul_hull": [len(p) for p in hull_cluster.values()],
        "luas_deg2": [luas_poligon(p) for p in hull_cluster.values()],
    })
    st.dataframe(luas.set_index("cluster"))

# TAB 4: ZONA RISIKO
with tab_zona:
    st.subheader("Ringkasan zonasi per klaster")
    st.dataframe(ringkasan_zona.set_index("cluster"))

    st.subheader("Peta zona risiko gempa susulan")
    fig_peta = gambar_peta_zona(df_jawa, hasil_zona, warna_klaster)
    st.pyplot(fig_peta)

    st.subheader("Luas hull zona per klaster (derajat², planar)")
    luas_zona = pd.DataFrame([
        {"cluster": c,
         "luas_oranye_deg2": info["luas_oranye_km2"],
         "luas_kuning_deg2": info["luas_kuning_km2"]}
        for c, info in hasil_zona.items()
    ])
    st.dataframe(luas_zona.set_index("cluster"))

# TAB 5: GRAPH COLORING
with tab_graph:
    st.subheader("Ketetanggaan antar klaster")
    st.caption("Dua klaster bertetangga jika hull zona kuning mereka beririsan atau berjarak ≤ parameter tepi.")
    for node in graph_klaster:
        tetangga = sorted(graph_klaster[node])
        if tetangga:
            st.write(f"Klaster {node} → bertetangga dengan klaster {tetangga}")
        else:
            st.write(f"Klaster {node} → tidak ada tetangga")

    st.subheader("Hasil pewarnaan (Welsh-Powell)")
    jumlah = len(set(warna_klaster.values())) if warna_klaster else 0
    st.metric("Jumlah warna dipakai", jumlah)
    st.dataframe(
        pd.DataFrame({"cluster": list(warna_klaster.keys()),
                      "warna": list(warna_klaster.values())}).set_index("cluster")
    )
