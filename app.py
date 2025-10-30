import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Optional: heavy libs are only imported when needed
from typing import Tuple
from importlib.util import find_spec


APP_TITLE = "PA Behavioural Biometrics for Authentication"
DATA_PATH = Path("data/DSL-StrongPasswordData.csv")
PRD_PATH = Path("PA Behavioural Biometrics for Authentication (Chapter 1- 3) PRD.docx")


# -----------------------------
# Utilities
# -----------------------------
def read_docx_text(path: Path) -> str:
    """Read a .docx file without external deps by parsing document.xml.

    Falls back to a helpful message if the document body is not found.
    """
    if not path.exists():
        return f"PRD file not found at: {path}"
    try:
        with zipfile.ZipFile(path) as z:
            with z.open("word/document.xml") as f:
                xml_bytes = f.read()
        import xml.etree.ElementTree as ET
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        root = ET.fromstring(xml_bytes)
        paras = []
        for p in root.iterfind(".//w:p", ns):
            texts = []
            for t in p.iterfind('.//w:t', ns):
                if t.text:
                    texts.append(t.text)
            line = ''.join(texts).strip()
            if line:
                paras.append(line)
        return "\n\n".join(paras) if paras else "(Document has no extractable text content)"
    except Exception as e:
        return f"Could not parse DOCX: {e}"


@st.cache_data(show_spinner=False)
def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    # Normalize common column names if present
    # Many DSL variants use subject or user for identity
    if 'subject' in df.columns:
        df.rename(columns={'subject': 'user'}, inplace=True)
    elif 'user' not in df.columns:
        # Try an alternative naming, else create a synthetic id
        if 'User' in df.columns:
            df.rename(columns={'User': 'user'}, inplace=True)
        else:
            df.insert(0, 'user', 0)
    return df


def numeric_feature_columns(df: pd.DataFrame) -> list:
    exclude = {"user", "sessionIndex", "session", "rep", "timestamp"}
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in exclude]


def split_by_user(df: pd.DataFrame, user: int | str, test_size: float = 0.3, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    from sklearn.model_selection import train_test_split

    feats = numeric_feature_columns(df)
    X = df[feats].copy()
    y = (df["user"] == user).astype(int)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def train_classifier(X_train, y_train, model_name: str = "Logistic Regression"):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    if model_name == "SVM (RBF)":
        clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=0))
    else:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    clf.fit(X_train, y_train)
    return clf


def compute_eer(y_true, y_score) -> float:
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1 - tpr
    # EER is where FPR and FNR are equal; find closest point
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def compute_eer_threshold(y_true, y_score) -> float:
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float(thresholds[idx])


def compute_far_frr(y_true, y_pred_binary) -> tuple[float, float]:
    y_true = np.asarray(y_true)
    yb = np.asarray(y_pred_binary)
    impostor = y_true == 0
    genuine = y_true == 1
    far = float((np.sum((yb == 1) & impostor) / impostor.sum()) if impostor.any() else np.nan)
    frr = float((np.sum((yb == 0) & genuine) / genuine.sum()) if genuine.any() else np.nan)
    return far, frr


# -----------------------------
# UI Sections
# -----------------------------
def section_prd():
    st.header("PRD Overview")
    st.caption("Loaded from the provided DOCX file.")
    content = read_docx_text(PRD_PATH)
    st.text_area("PRD Content", value=content, height=500)


def section_dataset(df: pd.DataFrame):
    st.header("Dataset Explorer")
    st.write("Path:", f"`{DATA_PATH}`")

    st.subheader("Preview")
    st.dataframe(df.head(50), use_container_width=True)

    st.subheader("Summary")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Rows", f"{len(df):,}")
    with c2:
        st.metric("Columns", f"{df.shape[1]:,}")
    with c3:
        st.metric("Unique Users", f"{df['user'].nunique():,}")

    with st.expander("Describe numeric features"):
        st.dataframe(df[numeric_feature_columns(df)].describe().T, use_container_width=True)

    # Simple feature distribution explorer
    import altair as alt
    feats = numeric_feature_columns(df)
    if feats:
        feat = st.selectbox("Select feature to visualize", feats)
        chart = alt.Chart(df).mark_bar(opacity=0.8).encode(
            x=alt.X(f"{feat}:Q", bin=alt.Bin(maxbins=60), title=feat),
            y=alt.Y('count()', title='Count')
        ).properties(height=250)
        st.altair_chart(chart, use_container_width=True)


def section_auth_demo(df: pd.DataFrame):
    st.header("Authentication Demo (One-vs-Rest)")
    users = sorted(df['user'].unique().tolist())
    if not users:
        st.info("No users found in dataset.")
        return

    c1, c2, c3 = st.columns([2,1,1])
    with c1:
        selected_user = st.selectbox("Target user (genuine)", users, index=0)
    with c2:
        test_size = st.slider("Test size", 0.1, 0.5, 0.3, 0.05)
    with c3:
        model_options = ["Logistic Regression", "SVM (RBF)"]
        has_tf = False
        try:
            has_tf = find_spec("tensorflow") is not None
        except Exception:
            has_tf = False
        if has_tf:
            model_options.append("CNN (1D)")
        model_name = st.selectbox("Model", model_options)
        if not has_tf:
            st.caption("Enable CNN by installing TensorFlow: pip install tensorflow")

    feats = numeric_feature_columns(df)
    if len(feats) < 2:
        st.warning("Not enough numeric features to train a model.")
        return

    with st.spinner("Training model..."):
        from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
        X_train, X_test, y_train, y_test = split_by_user(df, selected_user, test_size=test_size)

        if model_name == "CNN (1D)":
            try:
                from sklearn.preprocessing import StandardScaler
                import tensorflow as tf  # noqa: F401
                from tensorflow.keras import layers, models, callbacks, optimizers

                scaler = StandardScaler()
                X_train_s = scaler.fit_transform(X_train)
                X_test_s = scaler.transform(X_test)
                X_train_s = np.expand_dims(X_train_s, -1)
                X_test_s = np.expand_dims(X_test_s, -1)

                inp = layers.Input(shape=(X_train_s.shape[1], 1))
                x = layers.Conv1D(32, 3, padding='same', activation='relu')(inp)
                x = layers.Conv1D(32, 3, padding='same', activation='relu')(x)
                x = layers.GlobalAveragePooling1D()(x)
                x = layers.Dense(32, activation='relu')(x)
                out = layers.Dense(1, activation='sigmoid')(x)
                model = models.Model(inp, out)
                model.compile(optimizer=optimizers.Adam(learning_rate=1e-3), loss='binary_crossentropy')

                # Balanced class weights
                from sklearn.utils.class_weight import compute_class_weight
                classes = np.array([0, 1])
                weights = compute_class_weight('balanced', classes=classes, y=y_train.to_numpy())
                class_weight = {0: float(weights[0]), 1: float(weights[1])}

                es = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
                model.fit(
                    X_train_s, y_train,
                    validation_split=0.2,
                    epochs=30,
                    batch_size=64,
                    verbose=0,
                    class_weight=class_weight,
                    callbacks=[es],
                )
                y_proba = model.predict(X_test_s, verbose=0).ravel()
            except Exception as e:
                st.error(f"CNN requires TensorFlow. Install with: pip install tensorflow\nError: {e}")
                return
        else:
            clf = train_classifier(X_train, y_train, model_name=model_name)
            y_proba = clf.predict_proba(X_test)[:, 1]

        y_pred = (y_proba >= 0.5).astype(int)

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        eer = compute_eer(y_test.to_numpy(), y_proba)
        eer_thr = compute_eer_threshold(y_test.to_numpy(), y_proba)
        cm = confusion_matrix(y_test, y_pred)
        far05, frr05 = compute_far_frr(y_test.to_numpy(), y_pred)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{acc:.3f}")
    c2.metric("ROC AUC", f"{auc:.3f}")
    c3.metric("EER", f"{eer:.3f}")
    c4.metric("FAR @0.50", f"{far05:.3f}")
    c5.metric("FRR @0.50", f"{frr05:.3f}")

    st.subheader("Confusion Matrix")
    st.write(pd.DataFrame(cm, index=["Impostor","Genuine"], columns=["Pred Impostor","Pred Genuine"]))

    # ROC curve
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    import altair as alt
    roc_df = pd.DataFrame({"FPR": fpr, "TPR": tpr})
    roc_chart = alt.Chart(roc_df).mark_line().encode(x="FPR:Q", y="TPR:Q").properties(height=250)
    st.subheader("ROC Curve")
    st.altair_chart(roc_chart, use_container_width=True)

    # Threshold analysis
    st.subheader("Threshold Analysis")
    threshold = st.slider("Decision threshold", 0.0, 1.0, 0.5, 0.01)
    y_thr = (y_proba >= threshold).astype(int)
    thr_acc = (y_thr == y_test.to_numpy()).mean()
    thr_far, thr_frr = compute_far_frr(y_test.to_numpy(), y_thr)
    st.write(f"Accuracy @ {threshold:.2f}: {thr_acc:.3f}")
    st.write(f"FAR @ {threshold:.2f}: {thr_far:.3f}")
    st.write(f"FRR @ {threshold:.2f}: {thr_frr:.3f}")
    st.caption(f"EER ~ {eer:.3f} at threshold ≈ {eer_thr:.2f}")


def main():
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)
    st.caption("Ch.1-3 PRD overview, dataset exploration, and a simple demo")

    with st.sidebar:
        st.header("Navigation")
        page = st.radio("Go to", ["Dataset Explorer", "Authentication Demo"], index=0)
        st.divider()
        st.write("Data file:")
        st.code(str(DATA_PATH))

    if page in ("Dataset Explorer", "Authentication Demo"):
        # Load dataset only when needed
        try:
            df = load_dataset(DATA_PATH)
        except Exception as e:
            st.error(f"Failed to load dataset: {e}")
            df = None

        if page == "Dataset Explorer" and df is not None:
            section_dataset(df)
        if page == "Authentication Demo" and df is not None:
            section_auth_demo(df)


if __name__ == "__main__":
    main()
