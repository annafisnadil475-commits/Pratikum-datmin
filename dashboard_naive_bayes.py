# ============================================================
# DASHBOARD KLASIFIKASI NAIVE BAYES
# Dataset contoh: prediksi status perjalanan mahasiswa
# Jalankan: streamlit run dashboard_naive_bayes.py
# ============================================================

import io
import warnings

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")

# -------------------- KONFIGURASI HALAMAN --------------------
st.set_page_config(
    page_title="Dashboard Naive Bayes",
    page_icon="📊",
    layout="wide",
)

# -------------------- DATA DEFAULT DARI NOTEBOOK --------------------
DATA_DEFAULT = """No\tCuaca\tJarak_Kos\tJam_Bangun\tTransportasi\tStatus (Target)
1\tCerah\tDekat\tPagi\tJalan_Kaki\tTepat_Waktu
2\tCerah\tDekat\tSiang\tMotor\tTepat_Waktu
3\tMendung\tDekat\tPagi\tMotor\tTepat_Waktu
4\tHujan\tSedang\tPagi\tAngkutan_Umum\tTepat_Waktu
5\tHujan\tJauh\tPagi\tMotor\tTerlambat
6\tHujan\tJauh\tSiang\tMotor\tTerlambat
7\tMendung\tJauh\tPagi\tAngkutan_Umum\tTepat_Waktu
8\tCerah\tSedang\tSiang\tMotor\tTerlambat
9\tCerah\tDekat\tPagi\tJalan_Kaki\tTepat_Waktu
10\tHujan\tSedang\tPagi\tJalan_Kaki\tTepat_Waktu
11\tCerah\tSedang\tSiang\tMotor\tTepat_Waktu
12\tMendung\tSedang\tPagi\tAngkutan_Umum\tTepat_Waktu
13\tMendung\tDekat\tPagi\tMotor\tTepat_Waktu
14\tHujan\tSedang\tSiang\tAngkutan_Umum\tTerlambat"""

st.title("📊 Dashboard Klasifikasi Naive Bayes")
st.caption(
    "Analisis dan prediksi status perjalanan berdasarkan cuaca, jarak kos, "
    "jam bangun, dan transportasi."
)

# -------------------- FUNGSI --------------------
@st.cache_data
def load_default_data():
    return pd.read_csv(io.StringIO(DATA_DEFAULT), sep="\t")


def make_model(feature_columns, reference_data):
    """Pipeline data kategorik menggunakan Categorical Naive Bayes.

    Daftar kategori diambil dari dataset agar kategori yang kebetulan hanya
    muncul pada data uji tetap memperoleh kode nonnegatif.
    """
    categories = []
    for feature in feature_columns:
        observed = reference_data[feature].dropna().astype(str).unique().tolist()
        categories.append(sorted(observed) + ["__KATEGORI_BARU__"])

    category_counts = [len(values) for values in categories]

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "kategori",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                categories=categories,
                                handle_unknown="use_encoded_value",
                                unknown_value=0,
                            ),
                        ),
                    ]
                ),
                feature_columns,
            )
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("naive_bayes", CategoricalNB(alpha=1.0, min_categories=category_counts)),
        ]
    )


def safe_train_test_split(X, y, test_size, random_state):
    """Stratifikasi agar proporsi kelas sebisa mungkin terjaga."""
    class_counts = y.value_counts()
    if len(class_counts) < 2 or class_counts.min() < 2:
        raise ValueError(
            "Setiap kelas target harus memiliki minimal 2 data agar "
            "pembagian data stratified dapat dilakukan."
        )
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


# -------------------- SIDEBAR: SUMBER DAN PENGATURAN --------------------
st.sidebar.header("⚙️ Pengaturan Dashboard")
uploaded_file = st.sidebar.file_uploader(
    "Unggah dataset CSV (opsional)",
    type=["csv"],
    help="Jika tidak mengunggah file, dashboard memakai 14 data contoh dari notebook.",
)

try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success("Dataset berhasil dimuat.")
    else:
        df = load_default_data()
        st.sidebar.info("Menggunakan dataset contoh dari notebook.")
except Exception as error:
    st.error(f"Dataset gagal dibaca: {error}")
    st.stop()

if df.empty:
    st.error("Dataset tidak memiliki baris data.")
    st.stop()

df.columns = df.columns.astype(str).str.strip()

# Pilih target
default_target = "Status (Target)" if "Status (Target)" in df.columns else df.columns[-1]
target_col = st.sidebar.selectbox(
    "Pilih kolom target/kelas",
    options=list(df.columns),
    index=list(df.columns).index(default_target),
)

# Kolom fitur: kolom No tidak dipakai sebagai prediktor pada dataset contoh
available_features = [c for c in df.columns if c != target_col]
default_features = [
    c for c in available_features
    if c.lower() not in ["no", "id", "nomor"]
]
if not default_features:
    default_features = available_features

feature_cols = st.sidebar.multiselect(
    "Pilih variabel prediktor",
    options=available_features,
    default=default_features,
)

test_size_percent = st.sidebar.slider(
    "Proporsi data uji (%)",
    min_value=20,
    max_value=40,
    value=30,
    step=5,
)
random_state = st.sidebar.number_input(
    "Random state",
    min_value=0,
    max_value=9999,
    value=42,
    step=1,
)

if not feature_cols:
    st.warning("Pilih minimal satu variabel prediktor pada sidebar.")
    st.stop()

# Kolom target kosong dibuang; fitur yang kosong akan diimputasi saat pemodelan
df = df.dropna(subset=[target_col]).copy()
df[target_col] = df[target_col].astype(str)
for col in feature_cols:
    df[col] = df[col].astype("object")

if df[target_col].nunique() < 2:
    st.error("Kolom target harus memiliki minimal dua kelas.")
    st.stop()

# -------------------- TAB DASHBOARD --------------------
tab_ringkasan, tab_eksplorasi, tab_model, tab_prediksi = st.tabs(
    ["🏠 Ringkasan", "📈 Eksplorasi Data", "🧠 Model Naive Bayes", "🔮 Prediksi"]
)

# -------------------- TAB 1: RINGKASAN --------------------
with tab_ringkasan:
    st.subheader("Ringkasan Dataset")

    total_data = len(df)
    total_fitur = len(feature_cols)
    total_kelas = df[target_col].nunique()
    missing_values = int(df[feature_cols + [target_col]].isna().sum().sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Jumlah Observasi", f"{total_data}")
    k2.metric("Jumlah Prediktor", f"{total_fitur}")
    k3.metric("Jumlah Kelas", f"{total_kelas}")
    k4.metric("Missing Value", f"{missing_values}")

    st.markdown("#### Distribusi Kelas Target")
    target_count = (
        df[target_col]
        .value_counts()
        .rename_axis("Kelas")
        .reset_index(name="Frekuensi")
    )
    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.dataframe(target_count, use_container_width=True, hide_index=True)
    with c2:
        fig_target = px.pie(
            target_count,
            names="Kelas",
            values="Frekuensi",
            hole=0.45,
            title=f"Proporsi {target_col}",
        )
        st.plotly_chart(fig_target, use_container_width=True)

    st.markdown("#### Data yang Digunakan")
    st.dataframe(df, use_container_width=True, hide_index=True)

# -------------------- TAB 2: EKSPLORASI DATA --------------------
with tab_eksplorasi:
    st.subheader("Analisis Frekuensi Variabel")

    selected_feature = st.selectbox(
        "Pilih variabel untuk melihat frekuensi",
        options=feature_cols,
    )

    frequency = (
        df[selected_feature]
        .fillna("Missing")
        .astype(str)
        .value_counts()
        .rename_axis("Kategori")
        .reset_index(name="Frekuensi")
    )

    col_a, col_b = st.columns([1, 1.3])
    with col_a:
        st.dataframe(frequency, use_container_width=True, hide_index=True)
    with col_b:
        fig_freq = px.bar(
            frequency,
            x="Kategori",
            y="Frekuensi",
            text="Frekuensi",
            title=f"Frekuensi {selected_feature}",
        )
        fig_freq.update_traces(textposition="outside")
        st.plotly_chart(fig_freq, use_container_width=True)

    st.markdown("#### Hubungan Prediktor dengan Kelas Target")
    selected_relation = st.selectbox(
        "Pilih prediktor",
        options=feature_cols,
        key="relation_feature",
    )
    relation = (
        df.groupby([selected_relation, target_col], dropna=False)
        .size()
        .reset_index(name="Frekuensi")
    )
    fig_relation = px.bar(
        relation,
        x=selected_relation,
        y="Frekuensi",
        color=target_col,
        barmode="group",
        text="Frekuensi",
        title=f"{target_col} berdasarkan {selected_relation}",
    )
    st.plotly_chart(fig_relation, use_container_width=True)

# -------------------- TAB 3: PEMODELAN DAN EVALUASI --------------------
with tab_model:
    st.subheader("Pemodelan Klasifikasi Naive Bayes")
    st.write(
        "Model yang digunakan adalah **Categorical Naive Bayes**, sesuai "
        "karakteristik prediktor pada dataset contoh yang berupa data kategorik."
    )

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    try:
        X_train, X_test, y_train, y_test = safe_train_test_split(
            X, y, test_size=test_size_percent / 100, random_state=int(random_state)
        )

        model = make_model(feature_cols, df)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(
            y_test, y_pred, average="weighted", zero_division=0
        )
        recall = recall_score(
            y_test, y_pred, average="weighted", zero_division=0
        )
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{accuracy:.2%}")
        m2.metric("Precision", f"{precision:.2%}")
        m3.metric("Recall", f"{recall:.2%}")
        m4.metric("F1-Score", f"{f1:.2%}")

        st.caption(
            f"Data latih: {len(X_train)} observasi | "
            f"Data uji: {len(X_test)} observasi | "
            f"Random state: {int(random_state)}"
        )

        st.markdown("#### Confusion Matrix")
        labels = list(model.classes_)
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        fig_cm = px.imshow(
            cm,
            x=labels,
            y=labels,
            text_auto=True,
            aspect="auto",
            labels={"x": "Prediksi", "y": "Aktual", "color": "Jumlah"},
            title="Confusion Matrix",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        st.markdown("#### Hasil Prediksi pada Data Uji")
        hasil_uji = X_test.reset_index(drop=True).copy()
        hasil_uji["Aktual"] = y_test.reset_index(drop=True)
        hasil_uji["Prediksi"] = y_pred
        hasil_uji["Keterangan"] = (
            hasil_uji["Aktual"] == hasil_uji["Prediksi"]
        ).map({True: "Benar", False: "Salah"})
        st.dataframe(hasil_uji, use_container_width=True, hide_index=True)

        st.markdown("#### Classification Report")
        report = classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        )
        report_df = pd.DataFrame(report).transpose().round(3)
        st.dataframe(report_df, use_container_width=True)

        st.info(
            "Catatan: dataset contoh hanya berisi 14 observasi. Nilai evaluasi "
            "dapat berubah mengikuti pembagian data latih dan data uji, sehingga "
            "belum dapat dianggap sebagai gambaran kinerja model pada populasi besar."
        )

        # Simpan model dan daftar fitur untuk tab prediksi dalam satu sesi
        st.session_state["nb_model"] = model
        st.session_state["nb_features"] = feature_cols
        st.session_state["nb_classes"] = labels

    except ValueError as error:
        st.error(f"Model belum dapat dilatih: {error}")
        st.info(
            "Periksa jumlah data pada setiap kelas. Untuk evaluasi yang lebih "
            "stabil, gunakan dataset yang lebih besar dan seimbang."
        )

# -------------------- TAB 4: PREDIKSI DATA BARU --------------------
with tab_prediksi:
    st.subheader("Prediksi Status dengan Naive Bayes")
    st.write(
        "Masukkan kategori untuk setiap prediktor. Model akan menghitung "
        "kelas dengan probabilitas posterior tertinggi."
    )

    # Model dilatih ulang menggunakan seluruh data agar prediksi memakai
    # informasi dari seluruh observasi yang tersedia.
    full_model = make_model(feature_cols, df)
    try:
        full_model.fit(df[feature_cols], df[target_col])

        with st.form("form_prediksi"):
            input_values = {}
            input_columns = st.columns(min(2, len(feature_cols)))

            for index, feature in enumerate(feature_cols):
                values = (
                    df[feature]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
                if not values:
                    values = ["Tidak diketahui"]

                with input_columns[index % len(input_columns)]:
                    input_values[feature] = st.selectbox(
                        feature.replace("_", " "),
                        options=values,
                        key=f"input_{feature}",
                    )

            submitted = st.form_submit_button(
                "🔍 Proses Prediksi",
                use_container_width=True,
            )

        if submitted:
            input_df = pd.DataFrame([input_values])
            prediction = full_model.predict(input_df)[0]
            probabilities = full_model.predict_proba(input_df)[0]
            classes = full_model.classes_

            st.markdown("### Hasil Prediksi")
            st.success(f"Prediksi kelas: **{prediction}**")

            probability_df = pd.DataFrame(
                {"Kelas": classes, "Probabilitas": probabilities}
            ).sort_values("Probabilitas", ascending=False)

            p1, p2 = st.columns([1, 1.2])
            with p1:
                st.dataframe(
                    probability_df.assign(
                        **{"Probabilitas (%)": (
                            probability_df["Probabilitas"] * 100
                        ).round(2)}
                    )[["Kelas", "Probabilitas (%)"]],
                    use_container_width=True,
                    hide_index=True,
                )
            with p2:
                fig_prob = px.bar(
                    probability_df,
                    x="Kelas",
                    y="Probabilitas",
                    text=probability_df["Probabilitas"].map(
                        lambda value: f"{value:.1%}"
                    ),
                    title="Probabilitas Setiap Kelas",
                    range_y=[0, 1],
                )
                st.plotly_chart(fig_prob, use_container_width=True)

            st.markdown("#### Data Input")
            st.dataframe(input_df, use_container_width=True, hide_index=True)

    except Exception as error:
        st.error(f"Prediksi tidak dapat dilakukan: {error}")

# -------------------- CATATAN KAKI --------------------
st.divider()
st.caption(
    "Dashboard dibuat menggunakan Python, Streamlit, Pandas, Plotly, "
    "dan Scikit-learn. Model: Categorical Naive Bayes."
)
