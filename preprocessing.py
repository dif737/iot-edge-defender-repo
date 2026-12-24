"""Shared preprocessing: imported by the notebook, app.py and the tests."""
import re
import numpy as np
import pandas as pd

TARGET = "Attack_type"
CLASSES = ["DDoS_ICMP", "DDoS_TCP", "DDoS_UDP", "Normal"]
MERGED_FILES = re.compile(r"^(DNN|ML)-EdgeIIoT", re.I)  # copies of the raw captures: never use

# Explicit lists instead of substring matching ("ip", "id", "port" ...)
NEVER = {"frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4",
         "arp.dst.proto_ipv4", "tcp.srcport", "tcp.dstport", "udp.port",
         "Attack_label", "Attack_type"}
# Capture/session artefacts: identify WHEN or in WHICH session a packet was recorded
ARTEFACTS = {"tcp.seq", "tcp.ack", "tcp.ack_raw", "tcp.checksum", "icmp.checksum",
             "icmp.seq_le", "icmp.transmit_timestamp", "udp.stream", "udp.time_delta",
             "mbtcp.trans_id", "mbtcp.unit_id", "http.tls_port"}

def _num(col: pd.Series) -> pd.Series:
    out = pd.to_numeric(col, errors="coerce")
    if out.isna().any() and col.dtype == object:   # tshark prints flags as hex, e.g. 0x00000010
        hexed = col.astype(str).str.strip().str.extract(r"^0[xX]([0-9a-fA-F]+)$")[0]
        out = out.fillna(hexed.map(lambda h: int(h, 16) if isinstance(h, str) else np.nan))
    return out

def to_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.reindex(columns=cols).apply(_num)
    return out.replace([np.inf, -np.inf], np.nan).astype(np.float32)

def temporal_split(pos_frac, gap: float = 0.005) -> np.ndarray:
    """Position of a row inside its capture file -> train/val/test, with guard gaps."""
    p = np.asarray(pos_frac, dtype=float)
    s = np.full(len(p), "gap", dtype=object)
    s[p < 0.70] = "train"
    s[(p >= 0.70 + gap) & (p < 0.85)] = "val"
    s[p >= 0.85 + gap] = "test"
    return s

def transform(df: pd.DataFrame, meta: dict) -> np.ndarray:
    """Raw rows -> model input. Fails loudly on missing columns or bad values."""
    missing = [c for c in meta["features"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    X = to_numeric(df, meta["features"])
    bad = int(X.isna().any(axis=1).sum())
    if bad:
        raise ValueError(f"{bad} rows contain non-numeric, NaN or Inf values")
    return meta["scaler"].transform(X).astype(np.float32)

def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
