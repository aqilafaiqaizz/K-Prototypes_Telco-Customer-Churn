import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

from kmodes.kprototypes import KPrototypes
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="K-Prototypes Telco Churn", layout="wide")
st.title("Segmentasi Pelanggan Telco dengan K-Prototypes")


# ---------- Fungsi ----------
@st.cache_data
def load_and_clean(file):
    df = pd.read_csv(file)
    df = df.replace(" ", np.nan)
    df["TotalCharges"] = df["TotalCharges"].fillna(0).astype(float)  # tenure 0 -> belum ada tagihan
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    return df


@st.cache_data
def prepare(df):
    x = df.drop(columns=["customerID", "Churn"])
    num_cols = x.select_dtypes(include="number").columns.tolist()
    cat_cols = x.select_dtypes(exclude="number").columns.tolist()

    scaler = StandardScaler()
    Zd = pd.DataFrame(scaler.fit_transform(x[num_cols]), columns=num_cols)

    X_kp = pd.concat([Zd, x[cat_cols].reset_index(drop=True)], axis=1)
    cat_idx = list(range(len(num_cols), len(num_cols) + len(cat_cols)))
    return X_kp, num_cols, cat_cols, cat_idx, scaler


@st.cache_data(show_spinner="Menghitung elbow (bisa agak lama)...")
def run_elbow(X_kp, cat_idx, k_max):
    costs = []
    for k in range(1, k_max + 1):
        kp = KPrototypes(n_clusters=k, random_state=42)
        kp.fit(X_kp, categorical=cat_idx)
        costs.append(kp.cost_)
    return costs


@st.cache_data(show_spinner="Menjalankan K-Prototypes...")
def run_kproto(X_kp, cat_idx, k):
    kp = KPrototypes(n_clusters=k, random_state=42)
    labels = kp.fit_predict(X_kp, categorical=cat_idx)
    return labels, kp.cluster_centroids_


# ---------- Sidebar ----------
st.sidebar.header("Pengaturan")
file = st.sidebar.file_uploader("Upload CSV (Telco Customer Churn)", type="csv")
k_max = st.sidebar.slider("K maksimum (elbow)", 3, 15, 10)
k = st.sidebar.number_input("Jumlah cluster (k)", 2, 10, 3)

if file is None:
    st.info("Upload dataset `WA_Fn-UseC_-Telco-Customer-Churn.csv` dulu di sidebar.")
    st.stop()

df = load_and_clean(file)
X_kp, num_cols, cat_cols, cat_idx, scaler = prepare(df)

tab_eda, tab_elbow, tab_prof, tab_vis = st.tabs(
    ["EDA", "Elbow", "Profiling", "Visualisasi"]
)

# ---------- EDA ----------
with tab_eda:
    st.subheader("Data")
    st.dataframe(df.head(50), use_container_width=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah baris", df.shape[0])
    c2.metric("Jumlah kolom", df.shape[1])
    c3.metric("Duplikasi", int(df.duplicated().sum()))
    st.subheader("Statistik Deskriptif")
    st.dataframe(df.describe(), use_container_width=True)
    st.subheader("Missing Value")
    st.dataframe(df.isnull().sum().rename("jumlah"), use_container_width=True)

# ---------- Elbow ----------
with tab_elbow:
    if st.button("Jalankan Elbow Method"):
        costs = run_elbow(X_kp, cat_idx, k_max)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(range(1, k_max + 1), costs, marker="o", markersize=6)
        ax.set_xlabel("Nilai K")
        ax.set_ylabel("Cost")
        ax.set_title("Elbow Method K-Prototypes")
        ax.set_xticks(range(1, k_max + 1))
        ax.grid(True)
        st.pyplot(fig)
    else:
        st.caption("Klik tombol untuk menghitung cost tiap k.")

# ---------- Clustering ----------
labels, centroids = run_kproto(X_kp, cat_idx, int(k))
df["Cluster"] = labels
cluster_order = sorted(df["Cluster"].unique())

# ---------- Profiling ----------
with tab_prof:
    st.subheader("Jumlah Anggota per Cluster")
    st.dataframe(df["Cluster"].value_counts().sort_index().rename("jumlah"))

    st.subheader("Centroid (satuan asli)")
    centroids_kp = pd.DataFrame(centroids, columns=num_cols + cat_cols)
    centroids_original = centroids_kp.copy()
    centroids_original[num_cols] = scaler.inverse_transform(
        centroids_kp[num_cols].astype(float)
    )
    st.dataframe(centroids_original, use_container_width=True)

    st.subheader("Rata-rata Variabel Numerik per Cluster")
    st.dataframe(df.groupby("Cluster")[num_cols].mean().round(2).T)

    st.subheader("Variabel Numerik yang Paling Membedakan Cluster (Eta²)")
    eta = {}
    for c in num_cols:
        groups = [df.loc[df["Cluster"] == g, c] for g in cluster_order]
        gm = df[c].mean()
        eta[c] = (
            sum(len(g) * (g.mean() - gm) ** 2 for g in groups)
            / ((df[c] - gm) ** 2).sum()
        )
    st.dataframe(pd.Series(eta, name="eta²").sort_values(ascending=False).round(3))

    st.subheader("Proporsi Variabel Kategorik per Cluster (%)")
    col_pick = st.selectbox("Pilih variabel", cat_cols + ["Churn"])
    st.dataframe(
        (pd.crosstab(df["Cluster"], df[col_pick], normalize="index") * 100).round(1)
    )

# ---------- Visualisasi ----------
with tab_vis:
    st.subheader("Boxplot Numerik per Cluster")
    cols = st.columns(len(num_cols))
    for ccol, c in zip(cols, num_cols):
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.boxplot(data=df, x="Cluster", y=c, ax=ax)
        ax.set_title(f"Distribusi {c} per Cluster")
        fig.tight_layout()
        ccol.pyplot(fig)
        plt.close(fig)

    st.subheader("Distribusi Kategorik per Cluster")
    vis_col = st.selectbox("Pilih variabel kategorik", cat_cols + ["Churn"], key="vis")
    prop = pd.crosstab(df["Cluster"], df[vis_col], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    prop.plot(kind="barh", stacked=True, ax=ax)
    ax.set_title(f"Distribusi {vis_col} per Cluster")
    ax.set_xlabel("Persentase (%)")
    ax.set_ylabel("Cluster")
    ax.legend(title=vis_col, bbox_to_anchor=(1.05, 1))
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
