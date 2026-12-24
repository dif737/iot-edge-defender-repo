"""IoT-Edge Defender dashboard (final version with persistent audit logging).

Run:
    IOT_DIR=/content/drive/MyDrive/iot-edge-defender-edgeiiotset streamlit run app.py
"""
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st

from preprocessing import softmax, transform

# --- Configuration ---
ROOT = Path(os.environ.get("IOT_DIR", "/content/drive/MyDrive/iot-edge-defender-edgeiiotset"))
PROC, ART = ROOT / "v2/processed", ROOT / "v2/artifacts"
AUDIT_JSONL = ART / "audit_log.jsonl"
RUNS = ART / "audit_runs"
DEPLOYED = "cnn1d_model_opt.onnx"
AMBIG_LABEL, AMBIG_PAIR, AMBIG_MAX = "DDoS_ICMP_ou_UDP", 0.9, 0.9

st.set_page_config(page_title="IoT-Edge Defender", layout="wide")
st.title("IoT-Edge Defender (Edge-IIoTset, per-packet classification)")


@st.cache_resource
def load_model(model_name: str):
    meta = joblib.load(PROC / "meta.joblib")  # pickle: load only files you produced
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ART / model_name), opts, providers=["CPUExecutionProvider"])
    return meta, sess


def append_audit_log(entry: dict) -> None:
    ART.mkdir(parents=True, exist_ok=True)
    with AUDIT_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_audit_log() -> pd.DataFrame:
    """Le JSONL est la source unique ; les anciennes entrées restent lisibles."""
    if not AUDIT_JSONL.exists():
        return pd.DataFrame()
    rows = [json.loads(x) for x in AUDIT_JSONL.read_text(encoding="utf-8").splitlines() if x.strip()]
    log = pd.DataFrame(rows)
    if "top_classes" in log:
        log["top_classes"] = log["top_classes"].map(lambda v: json.dumps(v, ensure_ascii=False))
    return log


def decide(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Classe la plus probable, sauf hésitation entre ICMP et UDP, signalée comme telle."""
    labels = classes[proba.argmax(1)].astype(object)
    names_ = list(classes)
    pair = proba[:, names_.index("DDoS_ICMP")] + proba[:, names_.index("DDoS_UDP")]
    labels[(pair >= AMBIG_PAIR) & (proba.max(1) < AMBIG_MAX)] = AMBIG_LABEL
    return labels


# --- Vérification des artefacts ---
OTHER_MODELS = (
    "cnn1d_model.onnx",
    "cnn1d_model_qint8_static.onnx",
    "cnn1d_model_qint8.onnx",
)
if not (ART / DEPLOYED).exists() or not (PROC / "meta.joblib").exists():
    st.error(f"Artefacts introuvables sous {ROOT / 'v2'}. Exécutez d'abord le notebook v2.")
    st.stop()

# --- Barre latérale ---
st.sidebar.header("Configuration")
names = [DEPLOYED]
if st.sidebar.checkbox("Afficher les modèles de comparaison (INT8 dégradés)"):
    names += [n for n in OTHER_MODELS if (ART / n).exists()]
name = st.sidebar.selectbox("Model", names)
meta, sess = load_model(name)
if "int8" in name:
    st.warning("Modèle INT8 écarté du déploiement : performances fortement dégradées. Comparaison uniquement.")

mode = st.sidebar.radio("Source", ["Upload CSV (démo)", "Échantillon du test (déjà évalué)"])
if mode.startswith("Upload"):
    up = st.sidebar.file_uploader("Raw packet CSV (tshark field names)", type="csv")
    if up is None:
        st.info("Chargez un CSV de paquets (par exemple demo_unseen.csv) pour lancer l'analyse.")
        st.stop()
    data = up.getvalue()
    try:
        up.seek(0)
        raw = pd.read_csv(up, low_memory=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        st.error(f"CSV illisible : {e}")
        st.stop()
    src_label = f"Upload : {up.name}"
else:
    test_path = PROC / "test.parquet"
    if not test_path.exists():
        st.error(f"Fichier introuvable : {test_path}")
        st.stop()
    test = pd.read_parquet(test_path)
    n = st.sidebar.slider("Batch size", 1, min(2000, len(test)), min(1088, len(test)))
    seed = int(st.sidebar.number_input("Seed", 0, 9999, 42))
    raw = test.sample(n=n, random_state=seed)
    data = raw.to_csv(index=False).encode("utf-8")
    src_label = f"test.parquet (n={n}, seed={seed})"
    st.warning("Ces paquets viennent du jeu de test : ce n'est pas une entrée nouvelle pour la démonstration.")

# --- Inférence ---
missing = [c for c in meta["features"] if c not in raw.columns]
if missing:
    st.error(f"Colonnes obligatoires absentes ({len(missing)}) : {', '.join(missing)}")
    st.stop()
try:
    if raw.empty:
        raise ValueError("Le fichier fourni ne contient aucune ligne.")
    t0 = time.perf_counter()
    X = transform(raw, meta)
    logits = sess.run(None, {"input": X})[0]
    proba = softmax(logits)
    ms = (time.perf_counter() - t0) * 1000
except ValueError as e:
    st.error(f"Erreur de validation des données : {e}")
    st.stop()

batch_hash = hashlib.sha256(data).hexdigest()[:12]
model_hash = hashlib.sha256((ART / name).read_bytes()).hexdigest()[:12]
model_size_kib = (ART / name).stat().st_size / 1024

classes = np.array(meta["classes"])
out = pd.DataFrame(
    {
        "row": raw.index,
        "class": decide(proba, classes),
        "score": np.round(proba.max(1), 4),
        **{f"p_{c}": np.round(proba[:, i], 4) for i, c in enumerate(classes)},
    }
)
alerts_count = int((out["class"] != "Normal").sum())
ambiguous_count = int((out["class"] == AMBIG_LABEL).sum())

# --- Journal d'audit : une entrée par analyse, pas à chaque rafraîchissement de la page ---
key = (name, batch_hash, src_label)
if st.session_state.get("last_key") != key:
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%S%f}_{batch_hash}"
    RUNS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RUNS / f"{run_id}.csv", index=False)  # décision par paquet
    append_audit_log({
        "ts_utc": now.isoformat(),
        "run_id": run_id,
        "model": name,
        "model_sha256_12": model_hash,
        "source": src_label,
        "sha256_12": batch_hash,
        "rows": int(len(out)),
        "latency_ms": round(float(ms), 2),
        "model_size_kib": round(float(model_size_kib), 2),
        "alerts": alerts_count,
        "ambiguous": ambiguous_count,
        "decision_rule": f"ambigu si pICMP+pUDP>={AMBIG_PAIR} et max<{AMBIG_MAX}",
        "top_classes": {str(k): int(v) for k, v in out["class"].value_counts().items()},
    })
    st.session_state.update(last_key=key, run_id=run_id, ts_utc=now.isoformat())
ts_utc = st.session_state["ts_utc"]

# --- Bandeau de traçabilité ---
st.caption(
    f"Source active : **{src_label}**  |  Modèle : `{name}`  |  "
    f"SHA-256 : `{batch_hash}`  |  Horodatage UTC : `{ts_utc}`"
)

# --- Indicateurs clés ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Packets", len(out))
c2.metric("Scaling + inference (ms)", f"{ms:.2f}")
c3.metric("Alerts", alerts_count)
c4.metric("Model size (KiB)", f"{model_size_kib:.1f}")
if ambiguous_count:
    st.warning(f"{ambiguous_count} paquet(s) : le modèle ne distingue pas ICMP de UDP. À vérifier par un analyste.")

# --- Classement des attaques ---
st.subheader("Attack ranking (by number of detections, not by severity)")
atk = out[out["class"] != "Normal"]
if atk.empty:
    st.info("No attack detected in this batch.")
else:
    rank = (
        atk.groupby("class")["score"]
        .agg(detections="count", mean_score="mean")
        .sort_values(["detections", "mean_score"], ascending=False)
        .reset_index()
    )
    rank.index += 1
    st.dataframe(rank, use_container_width=True)
st.caption("Scores are softmax outputs; check the reliability diagram (ECE) before reading them as probabilities.")

# --- Prédictions & export ---
st.subheader("Predictions (preview: first 200 rows)")
st.dataframe(out.head(200), use_container_width=True)
st.download_button(
    "Télécharger toutes les prédictions du lot (CSV)",
    data=out.to_csv(index=False).encode("utf-8"),
    file_name=f"predictions_{batch_hash}.csv",
    mime="text/csv",
)

# --- Corrigé de la démo (à charger après avoir montré les prédictions) ---
if mode.startswith("Upload"):
    key_file = st.file_uploader("Corrigé (demo_unseen_labels.csv)", type="csv", key="labels")
    if key_file is not None:
        truth = pd.read_csv(key_file)
        if "label" not in truth or len(truth) != len(out):
            st.error("Le corrigé doit contenir une colonne 'label' et autant de lignes que le CSV analysé.")
        else:
            st.subheader("Vérification : vrai label contre décision")
            y_true, y_pred = truth["label"].to_numpy(), out["class"].to_numpy()
            st.dataframe(pd.crosstab(y_true, y_pred, rownames=["vrai"], colnames=["décision"]))
            st.dataframe(pd.DataFrame(
                [{"class": c, "support": int((y_true == c).sum()),
                  "recall": float((y_pred[y_true == c] == c).mean()) if (y_true == c).any() else None}
                 for c in classes]))
            st.caption("Une décision ambiguë ne compte pas comme une bonne réponse dans le recall.")

# --- Tableau comparatif et calibration (produits par le notebook) ---
for file_name in ("comparative_table.csv", "benchmark_results.csv"):
    if (ART / file_name).exists():
        st.subheader("Model benchmark (from the notebook run)")
        st.dataframe(pd.read_csv(ART / file_name), use_container_width=True)
        st.caption("Métriques du split temporel, sans la règle d'ambiguïté. Voir les limites (vecteurs dupliqués).")
        break
fig = ROOT / "v2/images/fig15_reliability_diagram.png"
if fig.exists():
    with st.expander("Calibration des scores (diagramme de fiabilité)"):
        st.image(str(fig))

# --- Journal d'audit ---
st.subheader("Audit log (persistent traceability)")
log_df = read_audit_log()
if not log_df.empty:
    st.dataframe(log_df.tail(20).iloc[::-1], use_container_width=True)
    col_l1, col_l2 = st.columns(2)
    with col_l1:
        st.download_button(
            "Télécharger le journal d'audit (JSONL)",
            data=AUDIT_JSONL.read_text(encoding="utf-8"),
            file_name="audit_log.jsonl",
            mime="application/jsonl",
        )
    with col_l2:
        st.download_button(
            "Télécharger le journal d'audit (CSV)",
            data=log_df.to_csv(index=False),
            file_name="audit_log.csv",
            mime="text/csv",
        )
