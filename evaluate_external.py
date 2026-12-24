"""Evaluate the trained models on capture files that were NOT used for training.

  python evaluate_external.py --csv my_udp_flood.csv:DDoS_UDP --csv my_normal.csv:Normal
  python evaluate_external.py --csv labelled.csv          # file already has an Attack_type column

Each CSV holds raw tshark fields (same column names as the Edge-IIoTset files).
A label after ':' overrides the file's Attack_type, for captures labelled by session.
"""
import argparse, json, os
from pathlib import Path
import joblib, numpy as np, onnxruntime as ort, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score
from preprocessing import CLASSES, TARGET, transform

ap = argparse.ArgumentParser()
ap.add_argument("--csv", action="append", required=True, help="path[:label], repeatable")
ap.add_argument("--root", default=os.environ.get("IOT_DIR", "/content/drive/MyDrive/iot-edge-defender-edgeiiotset"))
ap.add_argument("--name", default="external")
a = ap.parse_args()
root = Path(a.root); proc, art = root / "v2/processed", root / "v2/artifacts"
meta = joblib.load(proc / "meta.joblib")

frames = []
for spec in a.csv:
    path, _, label = spec.partition(":")
    d = pd.read_csv(path, low_memory=False)
    if label: d[TARGET] = label
    if TARGET not in d: raise SystemExit(f"{path}: no {TARGET} column; use path:label")
    d["_src"] = Path(path).name; frames.append(d)
df = pd.concat(frames, ignore_index=True)
df[TARGET] = df[TARGET].astype(str).str.strip()

X = transform(df, meta)                       # same scaler, same columns as training
known = df[TARGET].isin(CLASSES).to_numpy()
y = df.loc[known, TARGET].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
print(df.groupby(["_src", TARGET]).size())

models = {"RandomForest": art / "rf_model.joblib"}
for n in ("cnn1d_model.onnx", "cnn1d_model_qint8_static.onnx"):
    models[n] = art / n
results = {}
for name, path in models.items():
    if not path.exists(): continue
    if path.suffix == ".joblib":
        proba = joblib.load(path).predict_proba(X)
    else:
        o = ort.SessionOptions(); o.intra_op_num_threads = 1
        lg = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"]).run(None, {"input": X})[0]
        e = np.exp(lg - lg.max(1, keepdims=True)); proba = e / e.sum(1, keepdims=True)
    pred = proba.argmax(1); r = {"n_known_class_rows": int(known.sum())}
    if known.any():
        present = sorted(set(y))                       # score only classes that exist in this test set
        r["macro_f1_present_classes"] = float(f1_score(y, pred[known], labels=present, average="macro", zero_division=0))
        r["report"] = classification_report(y, pred[known], labels=present, target_names=[CLASSES[i] for i in present],
                                            output_dict=True, zero_division=0)
        cm = confusion_matrix(y, pred[known], labels=list(range(len(CLASSES))))
        ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(cmap="Blues", values_format="d", xticks_rotation=40)
        plt.title(f"{name} on {a.name}"); plt.savefig(art / f"{a.name}_{name}_confusion.png", dpi=300, bbox_inches="tight"); plt.close()
    unk = df.loc[~known]                                # attack types the model was never trained on
    if len(unk):
        r["unknown_attack_predicted_as"] = {t: pd.Series(np.array(CLASSES)[pred[~known][(unk[TARGET] == t).to_numpy()]]).value_counts().to_dict()
                                            for t in unk[TARGET].unique()}
    results[name] = r
    print(f"\n== {name}: macro-F1 (present classes) = {r.get('macro_f1_present_classes')}")
    if known.any(): print(classification_report(y, pred[known], labels=present, target_names=[CLASSES[i] for i in present], zero_division=0))
    if "unknown_attack_predicted_as" in r: print("Unknown attacks ->", r["unknown_attack_predicted_as"])
(art / f"{a.name}_results.json").write_text(json.dumps(results, indent=2, default=float))
print("Saved to", art)
