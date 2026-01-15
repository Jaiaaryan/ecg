"""Utilities to upsample and pack ECG ground-truth container CSVs.

This repo's GT CSVs are in "container" form: columns are 12 leads, and many
entries are NaN because only one 2.5s block is present per lead (except lead II,
which is the full 10s rhythm strip).

Predictions in this project are typically at 1000 Hz (short leads=2500 samples,
lead II=10000 samples). Some GT files are at 500 Hz (short=1250, II=5000).

This module provides:
- resample_1d: deterministic linear resampling to a target length
- pack_container_df: extract each lead's valid segment(s) and resample to fixed lengths

No model changes; intended for post-extraction training datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


LEADS_ORDER: List[str] = [
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
]


def resample_1d(y: np.ndarray, target_len: int) -> np.ndarray:
    """Resample 1D signal to exactly target_len using linear interpolation.

    Works well for ECG alignment/upsampling where we only need consistent length.
    (If you later want anti-alias filtering for downsampling, swap for resample_poly.)
    """

    y = np.asarray(y, dtype=np.float32)
    if y.ndim != 1:
        raise ValueError(f"resample_1d expects 1D, got shape {y.shape}")

    target_len = int(target_len)
    if target_len <= 0:
        raise ValueError("target_len must be > 0")

    if len(y) == target_len:
        return y.copy()
    if len(y) == 0:
        return np.zeros(target_len, dtype=np.float32)

    x_old = np.linspace(0.0, 1.0, num=len(y), dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, num=target_len, dtype=np.float32)
    out = np.interp(x_new, x_old, y).astype(np.float32)
    return out


def _finite_segment(y: np.ndarray) -> np.ndarray:
    """Extract the contiguous finite span from a container lead column.

    The Kaggle GT container has one contiguous non-NaN segment per non-II lead.
    """

    y = np.asarray(y, dtype=np.float32)
    m = np.isfinite(y)
    if not np.any(m):
        return np.asarray([], dtype=np.float32)

    idx = np.flatnonzero(m)
    start, end = int(idx[0]), int(idx[-1]) + 1
    seg = y[start:end]

    # guard: sometimes edges can still contain NaNs due to formatting glitches
    seg = seg[np.isfinite(seg)]
    return seg.astype(np.float32)


@dataclass(frozen=True)
class PackedECG:
    """Packed signals ready for training."""

    fs_src: int
    fs_tgt: int
    short_len_tgt: int
    ii_len_tgt: int
    leads: Dict[str, np.ndarray]  # each lead is fixed length (short_len_tgt for all except II)
    ii_full: np.ndarray  # full lead II length ii_len_tgt

    def as_tensor_short(self, include_ii: bool = True) -> np.ndarray:
        """Return (12, short_len_tgt) tensor.

        If include_ii=True, the II channel is the first short_len_tgt samples of ii_full.
        """

        x = []
        for lead in LEADS_ORDER:
            if lead == "II":
                if include_ii:
                    x.append(self.ii_full[: self.short_len_tgt])
                else:
                    x.append(self.leads[lead])
            else:
                x.append(self.leads[lead])
        return np.stack(x, axis=0).astype(np.float32)


def infer_fs_from_container(df: pd.DataFrame) -> int:
    """Infer sampling rate from container CSV length assuming lead II is 10 seconds."""

    if "II" not in df.columns:
        raise KeyError("GT container missing lead 'II'")
    y_ii = df["II"].to_numpy()
    n = int(np.sum(np.isfinite(y_ii)))
    if n == 0:
        # fallback: use full row count
        n = len(df)
    # lead II represents 10s
    fs = int(round(n / 10.0))
    if fs <= 0:
        raise ValueError("Could not infer fs")
    return fs


def pack_container_df(
    df: pd.DataFrame,
    *,
    fs_tgt: int = 1000,
    short_seconds: float = 2.5,
    ii_seconds: float = 10.0,
    short_len_tgt: Optional[int] = None,
    ii_len_tgt: Optional[int] = None,
    leads_order: Iterable[str] = LEADS_ORDER,
) -> PackedECG:
    """Pack GT container df into fixed-length arrays, resampled to fs_tgt.

    - Non-II leads: extract finite segment and resample to short_len_tgt.
    - Lead II: take its full finite span and resample to ii_len_tgt.

    This handles your mismatch:
      GT: short=1250, II=5000 (fs=500)
      Pred: short=2500, II=10000 (fs=1000)
    """

    leads_order = list(leads_order)

    fs_src = infer_fs_from_container(df)

    if short_len_tgt is None:
        short_len_tgt = int(round(fs_tgt * float(short_seconds)))
    if ii_len_tgt is None:
        ii_len_tgt = int(round(fs_tgt * float(ii_seconds)))

    leads: Dict[str, np.ndarray] = {}

    # Lead II full
    y_ii = df["II"].to_numpy(dtype=np.float32)
    y_ii = y_ii[np.isfinite(y_ii)]
    if len(y_ii) == 0:
        raise ValueError("Lead II contains no finite values")
    ii_full = resample_1d(y_ii, ii_len_tgt)

    for lead in leads_order:
        if lead not in df.columns:
            raise KeyError(f"Missing lead column: {lead}")

        if lead == "II":
            leads[lead] = ii_full[:short_len_tgt].copy()
            continue

        seg = _finite_segment(df[lead].to_numpy())
        if len(seg) == 0:
            # If GT is missing for some reason, fill zeros (but caller may prefer to skip).
            leads[lead] = np.zeros(short_len_tgt, dtype=np.float32)
        else:
            leads[lead] = resample_1d(seg, short_len_tgt)

    return PackedECG(
        fs_src=int(fs_src),
        fs_tgt=int(fs_tgt),
        short_len_tgt=int(short_len_tgt),
        ii_len_tgt=int(ii_len_tgt),
        leads=leads,
        ii_full=ii_full,
    )


def load_and_pack_container_csv(
    csv_path: str | Path,
    *,
    fs_tgt: int = 1000,
    short_seconds: float = 2.5,
    ii_seconds: float = 10.0,
) -> PackedECG:
    df = pd.read_csv(csv_path)
    return pack_container_df(df, fs_tgt=fs_tgt, short_seconds=short_seconds, ii_seconds=ii_seconds)


def demo(csv_path: str | Path) -> None:
    packed = load_and_pack_container_csv(csv_path)
    x_short = packed.as_tensor_short(include_ii=True)
    print("Packed:")
    print("  fs_src:", packed.fs_src)
    print("  fs_tgt:", packed.fs_tgt)
    print("  x_short shape:", x_short.shape)
    print("  ii_full shape:", packed.ii_full.shape)
    for lead in LEADS_ORDER:
        arr = packed.leads[lead] if lead != "II" else packed.ii_full
        print(f"  {lead}: len={len(arr)} min={arr.min():.3f} max={arr.max():.3f}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Pack GT container CSV to match prediction lengths")
    ap.add_argument("csv", type=str, help="Path to GT container csv (e.g. data/train/<id>/<id>.csv)")
    ap.add_argument("--fs-tgt", type=int, default=1000)
    args = ap.parse_args()

    demo(args.csv)
