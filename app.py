"""
Analisis Gempa Pulau Jawa
- Pra-pemrosesan katalog gempa
- K-Means clustering (pemilihan k: elbow + silhouette)
- Klasifikasi zona gempa (mainshock / foreshock / aftershock)
- Convex hull divide & conquer berlapis per klaster
- Graph coloring pada hull antar klaster
"""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).resolve().parent
KANDIDAT_DATA = [
    BASE_DIR / "data" / "katalog_gempa.csv",
    BASE_DIR / "katalog_gempa.csv",
]

LAT_MIN, LAT_MAX = -9.0, -5.5
LON_MIN, LON_MAX = 105.0, 115.0
EXTENT_PETA = [104.5, 115.5, -9.3, -5.3]

WARNA_ZONA = {
    "merah": "#d62728",
    "oranye": "#ff7f0e",
    "kuning": "#f1c40f",
    "luar": "#bdbdbd",
}

st.set_page_config(page_title="Analisis Gempa Jawa", layout="wide")


# =========================================================
# 1. LOAD DATA & PRA-PEMROSESAN
# =========================================================
@st.cache_data
def load_data():
    for path in KANDIDAT_DATA:
        if path.exists():
            return pd.read_csv(path), str(path.relative_to(BASE_DIR))
    return None, None


def tambah_waktu(df):
    d = df.copy()
    d["waktu"] = pd.to_datetime(
        d["tgl"].astype(str).str.strip() + " " + d["ot"].astype(str).str.strip(),
        errors="coerce",
    )
    return d


def filter_jawa(df):
    mask = df["lat"].between(LAT_MIN, LAT_MAX) & df["lon"].between(LON_MIN, LON_MAX)
    return df[mask].dropna(subset=["lat", "lon", "mag"]).reset_index(drop=True)


# =========================================================
# 2. K-MEANS
# =========================================================
@st.cache_data
def cari_k_optimal(df_jawa, k_awal, k_akhir):
    koor = df_jawa[["lon", "lat"]].to_numpy()
    ks = list(range(k_awal, k_akhir + 1))
    inertia, silhouette = [], []
    for k in ks:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        label = model.fit_predict(koor)
        inertia.append(model.inertia_)
        if k > 1:
            # sample dipakai agar perhitungan silhouette tidak terlalu berat
            silhouette.append(
                silhouette_score(koor, label, sample_size=min(5000, len(koor)), random_state=42)
            )
        else:
            silhouette.append(np.nan)
    k_best = ks[int(np.nanargmax(silhouette))]
    return ks, inertia, silhouette, k_best


@st.cache_data
def jalankan_kmeans(df_jawa, k):
    koor = df_jawa[["lon", "lat"]].to_numpy()
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    label = model.fit_predict(koor)
    hasil = df_jawa.copy()
    hasil["cluster"] = label
    return hasil, model.cluster_centers_


# =========================================================
# 3. KLASIFIKASI ZONA GEMPA
# =========================================================
def haversine_km(lon1, lat1, lon2, lat2):
    R = 6371.0
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


@st.cache_data
def klasifikasi_zona(hasil_cluster, radius_oranye, radius_kuning, toleransi):
    hasil = []
    for c, sub in hasil_cluster.groupby("cluster"):
        d = (
            tambah_waktu(sub)
            .dropna(subset=["waktu"])
            .sort_values("waktu")
            .reset_index(drop=True)
        )
        if d.empty:
            continue

        idx_main = d["mag"].idxmax()          # mainshock = magnitudo terbesar
        main = d.loc[idx_main]
        jarak = haversine_km(d["lon"].to_numpy(), d["lat"].to_numpy(), main["lon"], main["lat"])

        setelah = (d["waktu"] > main["waktu"]).to_numpy()
        sebelum = (d["waktu"] < main["waktu"]).to_numpy()
        mag_dalam_toleransi = (d["mag"] >= main["mag"] - toleransi).to_numpy()

        peran = np.full(len(d), "lainnya", dtype=object)
        peran[setelah] = "aftershock"
        peran[sebelum & mag_dalam_toleransi] = "foreshock"
        peran[idx_main] = "mainshock"

        zona = np.full(len(d), "luar", dtype=object)
        zona[peran == "mainshock"] = "merah"
        aft = peran == "aftershock"
        zona[aft & (jarak <= radius_oranye)] = "oranye"
        zona[aft & (jarak > radius_oranye) & (jarak <= radius_kuning)] = "kuning"

        d["peran"] = peran
        d["jarak_km"] = jarak
        d["zona"] = zona
        hasil.append(d)

    return pd.concat(hasil, ignore_index=True) if hasil else pd.DataFrame()


# =========================================================
# 4. CONVEX HULL DIVIDE & CONQUER BERLAPIS
# =========================================================
def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def hull_dasar(pts):
    """Monotone chain (basis kasus dasar D&C)."""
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


def gabung(L, R):
    """Tahap combine: hull gabungan dibentuk dari simpul-simpul kedua hull."""
    return hull_dasar(L + R)


def convex_hull_dc(titik):
    pts = sorted({(float(x), float(y)) for x, y in titik})
    if not pts:
        return []

    def rekursi(p):
        if len(p) <= 3:
            return hull_dasar(p)
        mid = len(p) // 2
        return gabung(rekursi(p[:mid]), rekursi(p[mid:]))

    return rekursi(pts)


@st.cache_data
def hitung_hull_berlapis(df_zona):
    hasil = {}
    for c, sub in df_zona.groupby("cluster"):
        merah = sub[sub["zona"] == "merah"][["lon", "lat"]].to_numpy()
        oranye = sub[sub["zona"] == "oranye"][["lon", "lat"]].to_numpy()
        semua = sub[sub["zona"].isin(["oranye", "kuning"])][["lon", "lat"]].to_numpy()
        hasil[int(c)] = {
            "merah": convex_hull_dc(merah),        # lapisan inti
            "oranye": convex_hull_dc(oranye),      # lapisan dalam
            "aftershock": convex_hull_dc(semua),   # lapisan luar
        }
    return hasil


# =========================================================
# 5. GRAPH COLORING
# =========================================================
def _sumbu_normal(poly):
    poly = np.asarray(poly, dtype=float)
    tepi = np.roll(poly, -1, axis=0) - poly
    return np.column_stack([-tepi[:, 1], tepi[:, 0]])


def poligon_saling_tumpang_tindih(poly_a, poly_b):
    """Separating Axis Theorem: True jika kedua poligon bertabrakan."""
    a = np.asarray(poly_a, dtype=float)
    b = np.asarray(poly_b, dtype=float)
    if len(a) < 3 or len(b) < 3:
        return False
    for sumbu in np.vstack([_sumbu_normal(a), _sumbu_normal(b)]):
        norm = np.linalg.norm(sumbu)
        if norm == 0:
            continue
        ax_ = sumbu / norm
        pa, pb = a @ ax_, b @ ax_
        if pa.max() < pb.min() or pb.max() < pa.min():
            return False
    return True


def jarak_minimum(poly_a, poly_b):
    a = np.asarray(poly_a, dtype=float)
    b = np.asarray(poly_b, dtype=float)
    selisih = a[:, None, :] - b[None, :, :]
    return float(np.sqrt((selisih ** 2).sum(axis=2)).min())


class GraphColoring:
    def __init__(self, tepi=0.5):
        self.tepi = tepi
        self.graph = {}
        self.warna = {}

    def bangun_graph(self, daftar_poligon):
        ids = list(daftar_poligon.keys())
        self.graph = {i: set() for i in ids}
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                pa = np.asarray(daftar_poligon[ids[a]], dtype=float)
                pb = np.asarray(daftar_poligon[ids[b]], dtype=float)
                if len(pa) == 0 or len(pb) == 0:
                    continue
                if poligon_saling_tumpang_tindih(pa, pb) or jarak_minimum(pa, pb) <= self.tepi:
                    self.graph[ids[a]].add(ids[b])
                    self.graph[ids[b]].add(ids[a])
        return self.graph

    def coloring(self):
        """Greedy coloring, urutan node berdasarkan derajat tertinggi (Welsh-Powell)."""
        urutan = sorted(self.graph, key=lambda n: len(self.graph[n]), reverse=True)
        self.warna = {}
        for node in urutan:
            warna_tetangga = {self.warna[t] for t in self.graph[node] if t in self.warna}
            w = 0
            while w in warna_tetangga:
                w += 1
            self.warna[node] = w
        return self.warna

    def jumlah_warna(self):
        if not self.warna:
            return 0
        return len(set(self.warna.values()))


# =========================================================
# 6. HELPER PLOT
# =========================================================
def buat_peta():
    fig = plt.figure(figsize=(11, 8))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(EXTENT_PETA, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#f0efe9")
    ax.add_feature(cfeature.OCEAN, facecolor="#cfe6f7")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.6)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False
    return fig, ax


def gambar_poligon(ax, poly, warna, lw=2):
    pts = np.asarray(poly, dtype=float)
    if len(pts) >= 3:
        tutup = np.vstack([pts, pts[0]])
        ax.plot(tutup[:, 0], tutup[:, 1], "-", color=warna, lw=lw,
                transform=ccrs.PlateCarree(), zorder=3)
    elif len(pts) == 2:
        ax.plot(pts[:, 0], pts[:, 1], "-", color=warna, lw=lw,
                transform=ccrs.PlateCarree(), zorder=3)
    elif len(pts) == 1:
        ax.scatter(pts[:, 0], pts[:, 1], color=warna, s=60,
                   transform=ccrs.PlateCarree(), zorder=4)


def tampilkan(fig):
    st.pyplot(fig)
    plt.close(fig)


# =========================================================
# 7. APLIKASI STREAMLIT
# =========================================================
st.title("Analisis Gempa Pulau Jawa")
st.caption("K-Means clustering, zona gempa, convex hull berlapis, dan graph coloring")

df_raw, sumber = load_data()
if df_raw is None:
    st.error(
        "File katalog_gempa.csv tidak ditemukan. Letakkan di folder `data/` "
        "atau di folder yang sama dengan app.py."
    )
    st.stop()

df_jawa = filter_jawa(df_raw)

with st.sidebar:
    st.header("Pengaturan")
    k_rentang = st.slider("Rentang k untuk pencarian", 2, 20, (6, 9))
    mode_k = st.radio("Pemilihan k", ["auto (silhouette tertinggi)", "manual"])
    k_manual = st.slider("Nilai k manual", 2, 30, 20, disabled=mode_k.startswith("auto"))
    radius_oranye = st.slider("Radius zona oranye (km)", 10, 200, 50, 5)
    radius_kuning = st.slider("Radius zona kuning (km)", 50, 500, 150, 10)
    toleransi = st.slider("Toleransi foreshock (magnitudo)", 0.0, 2.0, 0.5, 0.1)
    tepi = st.slider("Jarak tepi graph (derajat)", 0.05, 2.0, 0.5, 0.05)

if radius_kuning <= radius_oranye:
    st.warning("Radius zona kuning harus lebih besar dari radius zona oranye.")
    st.stop()

with st.spinner("Menghitung K-Means, zona, dan hull..."):
    ks, inertia, silhouette, k_best = cari_k_optimal(df_jawa, k_rentang[0], k_rentang[1])
    K = k_best if mode_k.startswith("auto") else k_manual
    hasil_cluster, centroids = jalankan_kmeans(df_jawa, K)
    df_zona = klasifikasi_zona(hasil_cluster, radius_oranye, radius_kuning, toleransi)
    hull_lapisan = hitung_hull_berlapis(df_zona)

    graph_input = {c: lap["aftershock"] for c, lap in hull_lapisan.items() if len(lap["aftershock"]) > 0}
    gc = GraphColoring(tepi=tepi)
    graph = gc.bangun_graph(graph_input)
    warna_node = gc.coloring()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Data Pulau Jawa", f"{len(df_jawa):,}")
c2.metric("k terpilih", K)
c3.metric("Mainshock (klaster)", int((df_zona["peran"] == "mainshock").sum()) if not df_zona.empty else 0)
c4.metric("Jumlah warna graph", gc.jumlah_warna())

tab_data, tab_awal, tab_kmeans, tab_zona, tab_hull, tab_graph = st.tabs([
    "Data", "Visualisasi Awal", "K-Means", "Zona Gempa", "Convex Hull", "Graph Coloring",
])

# ---- Data ----
with tab_data:
    st.subheader("Katalog gempa")
    st.write(f"Sumber data: `{sumber}`")
    st.write(f"Jumlah data seluruh Indonesia: **{len(df_raw):,}**")
    st.write(f"Jumlah data Pulau Jawa: **{len(df_jawa):,}** (lat {LAT_MIN} s/d {LAT_MAX}, lon {LON_MIN} s/d {LON_MAX})")
    st.dataframe(df_raw.head(10))
    st.write(df_raw.describe())

# ---- Visualisasi awal ----
with tab_awal:
    st.subheader("Lokasi gempa berdasarkan magnitudo dan kedalaman")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=df_raw, x="lon", y="lat", hue="mag", size="depth",
                    sizes=(20, 200), palette="gist_rainbow", alpha=0.7, ax=ax)
    ax.set_title("Lokasi Gempa berdasarkan mag dan depth")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(title="Magnitude", bbox_to_anchor=(1.05, 1), loc="upper left")
    tampilkan(fig)

    st.subheader("Korelasi antar variabel numerik")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df_raw.corr(numeric_only=True), annot=True, cmap="gist_rainbow", fmt=".2f", ax=ax)
    ax.set_title("Korelasi Heatmap dari data gempa")
    tampilkan(fig)

# ---- K-Means ----
with tab_kmeans:
    st.subheader("Pemilihan k optimal")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(ks, inertia, marker="o")
    axes[0].set_title("Elbow Method (Inertia)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(alpha=0.3)
    axes[1].plot(ks, silhouette, marker="o", color="orange")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    tampilkan(fig)

    st.write(f"k dengan silhouette tertinggi: **{k_best}**. k yang dipakai: **{K}**.")

    st.subheader("Jumlah titik per cluster")
    st.dataframe(hasil_cluster["cluster"].value_counts().sort_index().rename("jumlah"))

    st.subheader("Sebaran klaster")
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.scatterplot(data=hasil_cluster, x="lon", y="lat", hue="cluster",
                    palette="tab20", s=40, alpha=0.7, ax=ax, legend="full")
    ax.scatter(centroids[:, 0], centroids[:, 1], c="black", marker="X", s=300,
               edgecolor="white", linewidth=1.5, label="centroid")
    ax.set_title(f"Klasifikasi KMeans gempa Jawa (k={K})")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(alpha=0.3)
    tampilkan(fig)

# ---- Zona gempa ----
with tab_zona:
    st.subheader("Mainshock per klaster")
    if df_zona.empty:
        st.info("Tidak ada data dengan waktu valid.")
    else:
        mainshock = df_zona[df_zona["peran"] == "mainshock"][["cluster", "waktu", "lon", "lat", "mag", "depth"]]
        st.dataframe(mainshock.reset_index(drop=True))

        st.subheader("Jumlah titik per zona")
        st.dataframe(df_zona["zona"].value_counts().rename("jumlah"))

        st.subheader("Peta zona")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(data=df_zona, x="lon", y="lat", hue="zona",
                        hue_order=["merah", "oranye", "kuning", "luar"],
                        palette=WARNA_ZONA, s=30, alpha=0.7, ax=ax)
        ax.set_title("Zona gempa per klaster")
        ax.grid(alpha=0.3)
        tampilkan(fig)

# ---- Convex hull berlapis ----
with tab_hull:
    st.subheader("Convex hull berlapis per klaster")
    st.caption("Garis tebal: lapisan luar (oranye + kuning). Garis sedang: lapisan dalam (oranye). Titik: mainshock (merah).")
    fig, ax = buat_peta()
    for c in sorted(hull_lapisan):
        w = plt.cm.tab20(c % 20)
        lap = hull_lapisan[c]
        gambar_poligon(ax, lap["aftershock"], w, lw=1.5)
        gambar_poligon(ax, lap["oranye"], w, lw=2.5)
        gambar_poligon(ax, lap["merah"], "red", lw=3)
    ax.scatter(centroids[:, 0], centroids[:, 1], c="black", marker="X", s=250,
               edgecolor="white", linewidth=1.2, transform=ccrs.PlateCarree(),
               zorder=5, label="Centroid")
    ax.legend(handles=[Line2D([0], [0], marker="X", color="w", markerfacecolor="black",
                              markersize=12, label="Centroid")], loc="upper right")
    ax.set_title(f"Convex Hull Divide & Conquer per Klaster K-Means (k={K}) - Pulau Jawa")
    tampilkan(fig)

    st.subheader("Jumlah simpul hull per klaster")
    ringkasan = pd.DataFrame([
        {"cluster": c,
         "simpul_inti": len(hull_lapisan[c]["merah"]),
         "simpul_dalam": len(hull_lapisan[c]["oranye"]),
         "simpul_luar": len(hull_lapisan[c]["aftershock"])}
        for c in sorted(hull_lapisan)
    ])
    st.dataframe(ringkasan)

# ---- Graph coloring ----
with tab_graph:
    st.subheader("Graph coloring antar klaster")
    st.write(f"Jumlah node: **{len(graph)}**. Jumlah sisi: **{sum(len(v) for v in graph.values()) // 2}**. "
             f"Jumlah warna terpakai: **{gc.jumlah_warna()}**.")
    st.caption("Dua klaster dianggap bertetangga jika hull lapisan luarnya bertabrakan atau jaraknya <= jarak tepi.")

    fig, ax = buat_peta()
    for c, lap in hull_lapisan.items():
        if len(lap["aftershock"]) == 0:
            continue
        w = warna_node.get(c, 0)
        gambar_poligon(ax, lap["aftershock"], plt.cm.tab10(w % 10), lw=2.5)
    ax.set_title("Pewarnaan graph pada hull lapisan luar per klaster")
    tampilkan(fig)

    st.subheader("Warna tiap klaster")
    st.dataframe(pd.DataFrame([
        {"cluster": c, "warna": w, "tetangga": sorted(graph.get(c, set()))}
        for c, w in sorted(warna_node.items())
    ]))
