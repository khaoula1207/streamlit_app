
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

st.set_page_config(
    page_title="TMDB Movie Profitability Prediction",
    page_icon="🎬",
    layout="wide"
)

@st.cache_resource
def load_package():
    return joblib.load("movie_model_package.pkl")

package = load_package()

model               = package["model"]
scaler              = package["scaler"]
feature_names       = package["feature_names"]
input_columns       = package["input_columns"]
cat_cols            = package["cat_cols"]
num_cols            = package["num_cols"]
numeric_medians     = package["numeric_medians"]
categorical_modes   = package["categorical_modes"]
categorical_options = package["categorical_options"]
numeric_ranges      = package["numeric_ranges"]
best_model_name     = package["best_model_name"]
comparison_df       = package["comparison_df"]

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
st.sidebar.title("🎬 Movie Info")
st.sidebar.write("Renseignez les caractéristiques du film :")

user_input = {}

for col in input_columns:
    if col in cat_cols:
        options = categorical_options.get(col, [])
        default_value = categorical_modes.get(col, options[0] if options else "")
        default_index = options.index(default_value) if default_value in options else 0
        user_input[col] = st.sidebar.selectbox(label=col, options=options, index=default_index)

    elif col in num_cols:
        info = numeric_ranges.get(col, {"min": 0.0, "max": 100.0, "median": 0.0})
        min_val = float(info["min"])
        max_val = float(info["max"])
        def_val = float(info["median"])

        if float(def_val).is_integer() and float(min_val).is_integer() and float(max_val).is_integer():
            user_input[col] = st.sidebar.number_input(
                label=col,
                min_value=int(min_val),
                max_value=int(max_val),
                value=int(def_val),
                step=1
            )
        else:
            user_input[col] = st.sidebar.number_input(
                label=col,
                min_value=min_val,
                max_value=max_val,
                value=def_val
            )

# ── MAIN PAGE ──────────────────────────────────────────────────────────────────
st.title("🎬 TMDB Movie Profitability Prediction")
st.markdown("Prédiction de rentabilité d'un film basée sur ses caractéristiques de production.")
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["🔮 Prédiction", "📊 Comparaison des modèles", "ℹ️ À propos"])

# ── TAB 1 ──────────────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Données saisies")
    input_df = pd.DataFrame([user_input])
    st.dataframe(input_df, use_container_width=True)

    def preprocess_input(df):
        df = df.copy()

        for col in cat_cols:
            if col in df.columns:
                df[col] = df[col].fillna(categorical_modes.get(col, "unknown"))
                df[col] = df[col].astype(str).str.strip().str.lower()

        for col in num_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                df[col] = df[col].fillna(numeric_medians.get(col, 0))

        df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)
        df_encoded = df_encoded.reindex(columns=feature_names, fill_value=0)
        df_scaled = scaler.transform(df_encoded)

        return df_scaled

    if st.button("🎬 Prédire la rentabilité", type="primary"):
        X_new = preprocess_input(input_df)
        prediction = model.predict(X_new)[0]

        probability = model.predict_proba(X_new)[0][1] if hasattr(model, "predict_proba") else None

        st.markdown("---")
        st.subheader("Résultat")

        col1, col2, col3 = st.columns(3)

        with col1:
            if prediction == 1:
                st.success("✅ Film probablement RENTABLE")
            else:
                st.error("❌ Film probablement NON RENTABLE")

        with col2:
            if probability is not None:
                st.metric("Probabilité de rentabilité", f"{probability * 100:.1f}%")

        with col3:
            if probability is not None:
                if probability >= 0.70:
                    st.info("💚 Profil très favorable")
                elif probability >= 0.40:
                    st.warning("🟡 Profil intermédiaire")
                else:
                    st.error("🔴 Profil défavorable")

        if probability is not None:
            st.progress(float(probability))

        st.caption(f"Modèle utilisé : {best_model_name}")

# ── TAB 2 ──────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Comparaison des modèles")

    display_cols = ["Model", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    st.dataframe(comparison_df[display_cols].round(4).reset_index(drop=True))

    st.caption("🏆 Meilleur modèle basé sur Recall + F1-score")

# ── TAB 3 ──────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("À propos")
    st.markdown("Projet TMDB Movie Prediction - Machine Learning + Streamlit Deployment")
