# pyright: reportMissingImports=false

import argparse
import csv
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from postprocess.gt_pack import load_and_pack_container_csv

# Reuse the inference pipeline
from predict import LEADS_ORDER, PhysioPipeline, series_dict


def _write_float_csv(path: Path, data: np.ndarray, columns: list[str]) -> None:
    """Fast CSV writer for numeric arrays.

    Uses numpy.savetxt to avoid pandas overhead when writing many small CSVs.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data, dtype=np.float32)
    header = ",".join(columns)
    np.savetxt(
        str(path),
        arr,
        delimiter=",",
        header=header,
        comments="",
        fmt="%.8g",
    )


def dw(d: dict[str, np.ndarray], alpha: float = 0.33) -> dict[str, np.ndarray]:
    """Einthoven correction on SHORT leads only: II_short ≈ I + III.

    Matches the notebook's correction.
    """
    if all(k in d for k in ["I", "II", "III"]):
        L1 = d["I"].astype(np.float32)
        L2 = d["II"].astype(np.float32)
        L3 = d["III"].astype(np.float32)

        # Use the first 2.5s of lead II as II_short
        n = min(len(L1), len(L3), len(L2))
        if n > 0:
            L1 = L1[:n]
            L3 = L3[:n]
            L2s = L2[:n]
            error = L2s - (L1 + L3)
            d["I"] = (L1 + (alpha * error)).astype(np.float32)
            d["III"] = (L3 + (alpha * error)).astype(np.float32)

    return d


def dict_to_df_pred(d_series: dict[str, np.ndarray], df_signal: pd.DataFrame, fs: int, sig_len: int) -> pd.DataFrame:
    """Place predicted short-leads into the GT non-NaN span (like the notebook)."""
    pred = {lead: np.full(sig_len, np.nan, dtype=np.float32) for lead in LEADS_ORDER}

    expected_short = int(round(fs * 2.5))

    # Lead II is full length
    y_ii = np.asarray(d_series.get("II", np.zeros(sig_len)), dtype=np.float32)
    if len(y_ii) != sig_len:
        y_ii = np.interp(np.linspace(0, 1, sig_len), np.linspace(0, 1, len(y_ii)), y_ii)
    pred["II"] = y_ii

    for lead in LEADS_ORDER:
        if lead == "II":
            continue

        y = d_series.get(lead)
        if y is None:
            continue

        y = np.asarray(y, dtype=np.float32)
        if len(y) != expected_short:
            y = np.interp(np.linspace(0, 1, expected_short), np.linspace(0, 1, len(y)), y).astype(np.float32)

        mask = df_signal[lead].notna().values
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            continue

        start, end = int(idx[0]), int(idx[-1]) + 1
        n_seg = end - start

        y_seg = y[:n_seg]
        if len(y_seg) < n_seg and len(y_seg) > 0:
            y_seg = np.pad(y_seg, (0, n_seg - len(y_seg)), mode="edge")

        pred[lead][start:end] = y_seg

    return pd.DataFrame(pred, index=df_signal.index, columns=LEADS_ORDER)


def packed_to_container_df(packed, *, sig_len: int = 10000, short_len: int = 2500) -> pd.DataFrame:
    """Create a container-like DataFrame (NaNs outside short lead spans).

    This matches our prediction convention:
    - lead II: full length sig_len
    - other leads: finite values for the first short_len samples, NaN afterwards
    """

    data: dict[str, np.ndarray] = {}
    for lead in LEADS_ORDER:
        if lead == "II":
            y = np.asarray(packed.ii_full, dtype=np.float32)
            if len(y) != sig_len:
                y = np.interp(np.linspace(0, 1, sig_len), np.linspace(0, 1, len(y)), y).astype(np.float32)
            data[lead] = y
        else:
            y = np.asarray(packed.leads[lead], dtype=np.float32)
            if len(y) != short_len:
                y = np.interp(np.linspace(0, 1, short_len), np.linspace(0, 1, len(y)), y).astype(np.float32)
            out = np.full(sig_len, np.nan, dtype=np.float32)
            out[:short_len] = y
            data[lead] = out

    return pd.DataFrame(data, columns=LEADS_ORDER)


# --- Official-ish metric code (copied from the notebook; minimal dependencies) ---
MAX_TIME_SHIFT = 0.2
PERFECT_SCORE = 384


class ParticipantVisibleError(Exception):
    pass


def compute_power(label: np.ndarray, prediction: np.ndarray) -> tuple[float, float]:
    if label.ndim != 1 or prediction.ndim != 1:
        raise ParticipantVisibleError("Inputs must be 1-dimensional arrays.")

    finite_mask = np.isfinite(prediction)
    if not np.any(finite_mask):
        raise ParticipantVisibleError("The 'prediction' array contains no finite values (all NaN or inf).")

    prediction = prediction.copy()
    prediction[~np.isfinite(prediction)] = 0

    noise = label - prediction
    p_signal = float(np.sum(label**2))
    p_noise = float(np.sum(noise**2))
    return p_signal, p_noise


def compute_snr(signal: float, noise: float) -> float:
    if noise == 0:
        return float(PERFECT_SCORE)
    if signal == 0:
        return 0.0
    return float(min(signal / noise, PERFECT_SCORE))


def align_signals(label: np.ndarray, pred: np.ndarray, max_shift: int) -> np.ndarray:
    import scipy.optimize
    import scipy.signal

    if np.any(~np.isfinite(label)):
        raise ParticipantVisibleError("values in label should all be finite")
    if np.sum(np.isfinite(pred)) == 0:
        raise ParticipantVisibleError("prediction cannot all be infinite")

    label_arr = np.asarray(label, dtype=np.float64)
    pred_arr = np.asarray(pred, dtype=np.float64)

    label_centered = label_arr - np.mean(label_arr)
    pred_centered = pred_arr - np.mean(pred_arr)

    correlation = scipy.signal.correlate(label_centered, pred_centered, mode="full")
    lags = scipy.signal.correlation_lags(len(label_arr), len(pred_arr), mode="full")

    valid = (lags >= -max_shift) & (lags <= max_shift)
    max_corr = np.nanmax(correlation[valid])

    all_max_idx = np.flatnonzero(correlation == max_corr)
    best_idx = min(all_max_idx, key=lambda i: abs(lags[i]))
    time_shift = int(lags[best_idx])

    start_padding_len = max(time_shift, 0)
    pred_slice_start = max(-time_shift, 0)
    pred_slice_end = min(len(label_arr) - time_shift, len(pred_arr))
    end_padding_len = max(len(label_arr) - len(pred_arr) - time_shift, 0)

    aligned_pred = np.concatenate(
        [
            np.full(start_padding_len, np.nan),
            pred_arr[pred_slice_start:pred_slice_end],
            np.full(end_padding_len, np.nan),
        ]
    )

    def objective(v_shift: float) -> float:
        return float(np.nansum((label_arr - (aligned_pred - v_shift)) ** 2))

    if np.any(np.isfinite(label_arr) & np.isfinite(aligned_pred)):
        res = scipy.optimize.minimize_scalar(objective, method="Brent")
        aligned_pred -= float(res.x)

    return aligned_pred


def _calculate_image_score(group: pd.DataFrame) -> float:
    unique_fs = group["fs"].unique()
    if len(unique_fs) != 1:
        raise ParticipantVisibleError("Sampling frequency should be consistent across each ECG.")
    fs = int(unique_fs[0])

    ii = group[group["lead"] == "II"]
    if ii.empty:
        raise ParticipantVisibleError("Missing lead II in this image group.")

    expected_len = fs * 10
    if len(ii) != expected_len:
        raise ParticipantVisibleError(f"Lead II length {len(ii)} != expected {expected_len} (fs={fs})")

    sum_signal = 0.0
    sum_noise = 0.0

    for lead in LEADS_ORDER:
        sub = group[group["lead"] == lead]
        if sub.empty:
            raise ParticipantVisibleError(f"Missing lead {lead} in this image group.")

        label = sub["value_true"].to_numpy()
        pred = sub["value_pred"].to_numpy()

        aligned_pred = align_signals(label, pred, int(fs * MAX_TIME_SHIFT))
        p_signal, p_noise = compute_power(label, aligned_pred)
        sum_signal += float(p_signal)
        sum_noise += float(p_noise)

    return float(compute_snr(sum_signal, sum_noise))


def snr_score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str = "id") -> float:
    for df in [solution, submission]:
        if row_id_column_name not in df.columns:
            raise ParticipantVisibleError(f"'{row_id_column_name}' column not found.")
        if df["value"].isna().any():
            raise ParticipantVisibleError("NaN exists in solution/submission")
        if not np.isfinite(df["value"]).all():
            raise ParticipantVisibleError("Infinity exists in solution/submission")

    submission = submission[[row_id_column_name, "value"]]
    merged = pd.merge(solution, submission, on=row_id_column_name, suffixes=("_true", "_pred"))

    merged["image_id"] = merged[row_id_column_name].str.split("_").str[0]
    merged["row_id"] = merged[row_id_column_name].str.split("_").str[1].astype("int64")
    merged["lead"] = merged[row_id_column_name].str.split("_").str[2]

    merged.sort_values(by=["image_id", "row_id", "lead"], inplace=True)
    image_scores = merged.groupby("image_id").apply(_calculate_image_score, include_groups=False)

    return max(float(10 * np.log10(image_scores.mean())), -PERFECT_SCORE)


def make_eval_dfs_from_container(base_id: str, fs: int, df_signal: pd.DataFrame, df_pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sol_rows: list[dict] = []
    sub_rows: list[dict] = []

    def extract_short_segment(arr_true: np.ndarray, arr_pred: np.ndarray):
        mask = np.isfinite(arr_true)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return None, None

        start, end = int(idx[0]), int(idx[-1]) + 1
        seg_true = arr_true[start:end]
        seg_pred = arr_pred[start:end]

        n_expected = int(np.floor(fs * 2.5))
        if len(seg_true) > n_expected:
            seg_true = seg_true[:n_expected]
            seg_pred = seg_pred[:n_expected]
        elif len(seg_true) < n_expected:
            pad = n_expected - len(seg_true)
            seg_true = np.concatenate([seg_true, np.full(pad, seg_true[-1])])
            seg_pred = np.concatenate([seg_pred, np.full(pad, seg_pred[-1])])

        return seg_true, seg_pred

    for lead in LEADS_ORDER:
        y_true = df_signal[lead].values.astype(np.float64)
        y_pred = df_pred[lead].values.astype(np.float64)

        if lead == "II":
            seg_true, seg_pred = y_true, y_pred
        else:
            seg_true, seg_pred = extract_short_segment(y_true, y_pred)
            if seg_true is None:
                continue

        for row_idx, (vt, vp) in enumerate(zip(seg_true, seg_pred)):
            row_id = f"{base_id}_{row_idx}_{lead}"
            sol_rows.append({"id": row_id, "fs": fs, "value": float(vt)})
            sub_rows.append({"id": row_id, "value": float(vp)})

    return pd.DataFrame(sol_rows), pd.DataFrame(sub_rows)


def hardlink_or_copy(src: Path, dst: Path, link_mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return

    if link_mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except Exception:
            pass

    shutil.copy2(src, dst)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Create train_data like test_fake, run predictions on train images, save debug stage images, pack GT, and compute SNR."
    )
    ap.add_argument("--train-dir", type=str, default="data/train")
    ap.add_argument("--out-dir", type=str, default="train_data")
    ap.add_argument(
        "--use-existing-out-dir",
        action="store_true",
        help="Skip building out_dir/test.csv and linking/copying images; use existing out_dir/test.csv and out_dir/*.png instead.",
    )
    ap.add_argument("--limit-ids", type=int, default=0, help="Only process first N train ids (0=all)")
    ap.add_argument("--max-sources", type=int, default=0, help="Only process first N sources per id (0=all)")
    ap.add_argument("--link-mode", type=str, default="hardlink", choices=["hardlink", "copy"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--save-debug", action="store_true", help="Save stage1 rectified + stage2 input debug images")
    ap.add_argument(
        "--save-preds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write per-image predicted signals as packed CSVs under out_dir/pred_packed (default: on).",
    )
    ap.add_argument(
        "--write-submission",
        action="store_true",
        help="Also write per-image submission-format CSVs under out_dir/pred_submission (can be large).",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="If results.csv exists, skip already processed sample_id rows and append new results.",
    )

    # weights (defaults match predict.py)
    ap.add_argument("--stage0-weight", type=str, default=str(Path("hengck23-submit-physionet") / "weight" / "stage0-last.checkpoint.pth"))
    ap.add_argument("--stage1-weight", type=str, default=str(Path("hengck23-submit-physionet") / "weight" / "stage1-last.checkpoint.pth"))
    ap.add_argument("--stage2-weight", type=str, default=str(Path("physio-seg-public-pytorch-net3_009_4200-v1") / "iter_0004200.pt"))

    return ap.parse_args()


def main() -> None:
    args = parse_args()
    train_dir = Path(args.train_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_packed_dir = out_dir / "gt_packed"
    gt_packed_dir.mkdir(parents=True, exist_ok=True)

    pred_packed_dir = out_dir / "pred_packed"
    if args.save_preds:
        pred_packed_dir.mkdir(parents=True, exist_ok=True)

    pred_submission_dir = out_dir / "pred_submission"
    if args.write_submission:
        pred_submission_dir.mkdir(parents=True, exist_ok=True)

    # Determine which train_ids and sample_ids to process
    meta_csv = out_dir / "test.csv"
    if args.use_existing_out_dir:
        if not meta_csv.exists():
            raise FileNotFoundError(f"Expected existing meta CSV at {meta_csv} (use --use-existing-out-dir only when it exists)")

        df_meta = pd.read_csv(meta_csv)
        if "id" not in df_meta.columns:
            raise ValueError(f"Invalid meta CSV (missing 'id' column): {meta_csv}")
        sample_ids_all = sorted(df_meta["id"].astype(str).unique().tolist())

        train_ids_all = sorted({sid.rsplit("-", 1)[0] for sid in sample_ids_all if "-" in sid})
        if args.limit_ids and args.limit_ids > 0:
            train_ids_all = train_ids_all[: args.limit_ids]

        # Build per-train_id sample_id list honoring --max-sources.
        train_id_to_samples: dict[str, list[str]] = {tid: [] for tid in train_ids_all}
        for sid in sample_ids_all:
            if "-" not in sid:
                continue
            tid, src = sid.rsplit("-", 1)
            if tid in train_id_to_samples:
                train_id_to_samples[tid].append(sid)

        for tid in list(train_id_to_samples.keys()):
            samples = sorted(train_id_to_samples[tid])
            if args.max_sources and args.max_sources > 0:
                samples = samples[: args.max_sources]
            train_id_to_samples[tid] = samples

        ids = train_ids_all
        print(f"[train_eval] using existing out_dir: {out_dir} (train_ids={len(ids)}, samples={sum(len(v) for v in train_id_to_samples.values())})")
    else:
        # 1) Build out_dir/test.csv + link/copy images into out_dir/
        ids = sorted([p.name for p in train_dir.iterdir() if p.is_dir()])
        if args.limit_ids and args.limit_ids > 0:
            ids = ids[: args.limit_ids]

        meta_rows: list[dict] = []

        print(f"[train_eval] indexing {len(ids)} train ids")

        train_id_to_samples = {}
        for train_id in ids:
            folder = train_dir / train_id
            gt_csv = folder / f"{train_id}.csv"
            if not gt_csv.exists():
                continue

            # Fixed convention (matches predictions/submission format)
            fs = 1000
            sig_len = 10000
            short_len = 2500

            # pack GT (requested)
            packed = load_and_pack_container_csv(gt_csv, fs_tgt=fs)

            # Keep lead II separate because it's 10s while other leads are 2.5s.
            # Skip if already written (makes --resume faster and avoids rewriting work).
            gt_short_path = gt_packed_dir / f"{train_id}_short.csv"
            gt_ii_path = gt_packed_dir / f"{train_id}_ii.csv"
            if not gt_short_path.exists():
                short_cols = [lead for lead in LEADS_ORDER if lead != "II"]
                short_mat = np.column_stack([np.asarray(packed.leads[lead], dtype=np.float32) for lead in short_cols])
                _write_float_csv(gt_short_path, short_mat, short_cols)
            if not gt_ii_path.exists():
                ii_mat = np.asarray(packed.ii_full, dtype=np.float32).reshape(-1, 1)
                _write_float_csv(gt_ii_path, ii_mat, ["II"])

            sources = sorted({p.stem.split("-")[-1] for p in folder.glob(f"{train_id}-*.png")})
            if args.max_sources and args.max_sources > 0:
                sources = sources[: args.max_sources]

            train_id_to_samples[train_id] = []
            for src in sources:
                sample_id = f"{train_id}-{src}"
                train_id_to_samples[train_id].append(sample_id)

                src_img = folder / f"{sample_id}.png"
                dst_img = out_dir / f"{sample_id}.png"
                if src_img.exists():
                    hardlink_or_copy(src_img, dst_img, args.link_mode)

                for lead in LEADS_ORDER:
                    meta_rows.append(
                        {
                            "id": sample_id,
                            "lead": lead,
                            "fs": fs,
                            "number_of_rows": sig_len if lead == "II" else short_len,
                        }
                    )

        pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)
        print(f"[train_eval] wrote {meta_csv} with {len(meta_rows)} rows")

    # 2) Predict + save debug stage images + compute SNR
    pipeline = PhysioPipeline(device=args.device)
    pipeline.load_models(Path(args.stage0_weight), Path(args.stage1_weight), Path(args.stage2_weight))

    results_path = out_dir / "results.csv"
    results_fieldnames = [
        "train_id",
        "source",
        "sample_id",
        "fs",
        "sig_len",
        "snr_score",
        "elapsed_sec",
        "debug_dir",
        "error",
    ]

    done_sample_ids: set[str] = set()
    if args.resume and results_path.exists():
        try:
            prev = pd.read_csv(results_path)
            if "sample_id" in prev.columns:
                done_sample_ids = set(prev["sample_id"].astype(str).tolist())
            print(f"[train_eval] resume enabled: found {len(done_sample_ids)} existing rows in {results_path}")
        except Exception as e:
            print(f"[warn] could not read existing results.csv for resume: {type(e).__name__}: {e}")

    write_mode = "a" if args.resume else "w"
    write_header = (write_mode == "w") or (not results_path.exists())

    processed = 0
    skipped = 0
    debug_backfilled = 0
    preds_backfilled = 0
    errors = 0

    # Stream results to disk so an interrupt doesn't lose progress.
    with results_path.open(write_mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results_fieldnames)
        if write_header:
            writer.writeheader()
            f.flush()

        for train_id in ids:
            folder = train_dir / train_id
            gt_csv = folder / f"{train_id}.csv"
            if not gt_csv.exists():
                continue

            fs = 1000
            sig_len = 10000

            packed = load_and_pack_container_csv(gt_csv, fs_tgt=fs)

            # Ensure GT packed CSVs exist even when using --use-existing-out-dir.
            gt_short_path = gt_packed_dir / f"{train_id}_short.csv"
            gt_ii_path = gt_packed_dir / f"{train_id}_ii.csv"
            if not gt_short_path.exists():
                short_cols = [lead for lead in LEADS_ORDER if lead != "II"]
                short_mat = np.column_stack([np.asarray(packed.leads[lead], dtype=np.float32) for lead in short_cols])
                _write_float_csv(gt_short_path, short_mat, short_cols)
            if not gt_ii_path.exists():
                ii_mat = np.asarray(packed.ii_full, dtype=np.float32).reshape(-1, 1)
                _write_float_csv(gt_ii_path, ii_mat, ["II"])
            df_signal = packed_to_container_df(packed, sig_len=sig_len, short_len=2500)

            sources = sorted({p.stem.split("-")[-1] for p in folder.glob(f"{train_id}-*.png")})
            if args.max_sources and args.max_sources > 0:
                sources = sources[: args.max_sources]

            for src in sources:
                sample_id = f"{train_id}-{src}"
                if done_sample_ids and sample_id in done_sample_ids:
                    if args.save_debug:
                        dbg_dir = out_dir / "debug" / sample_id
                        rectified_path = dbg_dir / "stage1_rectified.png"
                        stage2_input_path = dbg_dir / "stage2_input.png"

                        # Backfill debug artifacts if missing.
                        if not rectified_path.exists() or not stage2_input_path.exists():
                            img_path = out_dir / f"{sample_id}.png"
                            if img_path.exists():
                                try:
                                    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                                    if img_bgr is not None:
                                        s0_rgb = pipeline.run_stage0(img_bgr)
                                        s1_rgb = pipeline.run_stage1(s0_rgb)

                                        dbg_dir.mkdir(parents=True, exist_ok=True)
                                        cv2.imwrite(
                                            str(rectified_path),
                                            cv2.cvtColor(s1_rgb, cv2.COLOR_RGB2BGR),
                                        )

                                        img = s1_rgb[pipeline.y0 : pipeline.y1, pipeline.x0 : pipeline.x1]
                                        img = cv2.resize(img, (4352, 1696), interpolation=cv2.INTER_LINEAR)
                                        cv2.imwrite(
                                            str(stage2_input_path),
                                            cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                                        )
                                        debug_backfilled += 1
                                except KeyboardInterrupt:
                                    print("[train_eval] interrupted by user; partial results are saved.")
                                    return
                                except Exception:
                                    # Best-effort debug backfill; ignore.
                                    pass

                    if args.save_preds:
                        short_path = pred_packed_dir / f"{sample_id}_short.csv"
                        ii_path = pred_packed_dir / f"{sample_id}_ii.csv"
                        if not short_path.exists() or not ii_path.exists():
                            img_path = out_dir / f"{sample_id}.png"
                            if img_path.exists():
                                try:
                                    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                                    if img_bgr is not None:
                                        s0_rgb = pipeline.run_stage0(img_bgr)
                                        s1_rgb = pipeline.run_stage1(s0_rgb)
                                        _, series_4row = pipeline.run_stage2(s1_rgb, length=sig_len)
                                        d_series = dw(series_dict(series_4row))

                                        df_short_pred = pd.DataFrame(
                                            {lead: np.asarray(d_series[lead], dtype=np.float32)[:2500] for lead in LEADS_ORDER if lead != "II"}
                                        )
                                        df_ii_pred = pd.DataFrame({"II": np.asarray(d_series["II"], dtype=np.float32)[:sig_len]})

                                        df_short_pred.to_csv(short_path, index=False)
                                        df_ii_pred.to_csv(ii_path, index=False)
                                        preds_backfilled += 1
                                except KeyboardInterrupt:
                                    print("[train_eval] interrupted by user; partial results are saved.")
                                    return
                                except Exception:
                                    # Best-effort prediction backfill; ignore.
                                    pass

                    skipped += 1
                    continue

                img_path = out_dir / f"{sample_id}.png"
                if not img_path.exists():
                    continue

                start_t = time.perf_counter()
                try:
                    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                    if img_bgr is None:
                        raise FileNotFoundError(img_path)

                    s0_rgb = pipeline.run_stage0(img_bgr)
                    s1_rgb = pipeline.run_stage1(s0_rgb)

                    if args.save_debug:
                        dbg_dir = out_dir / "debug" / sample_id
                        dbg_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(dbg_dir / "stage1_rectified.png"), cv2.cvtColor(s1_rgb, cv2.COLOR_RGB2BGR))

                        # Save stage2 input (crop + resize)
                        img = s1_rgb[pipeline.y0 : pipeline.y1, pipeline.x0 : pipeline.x1]
                        img = cv2.resize(img, (4352, 1696), interpolation=cv2.INTER_LINEAR)
                        cv2.imwrite(str(dbg_dir / "stage2_input.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

                    _, series_4row = pipeline.run_stage2(s1_rgb, length=sig_len)
                    d_series = dw(series_dict(series_4row))
                    df_pred = dict_to_df_pred(d_series, df_signal, fs, sig_len)

                    if args.save_preds:
                        short_path = pred_packed_dir / f"{sample_id}_short.csv"
                        ii_path = pred_packed_dir / f"{sample_id}_ii.csv"

                        df_short_pred = pd.DataFrame(
                            {lead: df_pred[lead].to_numpy(dtype=np.float32)[:2500] for lead in LEADS_ORDER if lead != "II"}
                        )
                        df_ii_pred = pd.DataFrame({"II": df_pred["II"].to_numpy(dtype=np.float32)[:sig_len]})

                        df_short_pred.to_csv(short_path, index=False)
                        df_ii_pred.to_csv(ii_path, index=False)

                    solution, submission = make_eval_dfs_from_container(sample_id, fs, df_signal, df_pred)
                    snr = snr_score(solution, submission, row_id_column_name="id")
                    elapsed = time.perf_counter() - start_t

                    if args.write_submission:
                        submission.to_csv(pred_submission_dir / f"{sample_id}.csv", index=False)

                    writer.writerow(
                        {
                            "train_id": train_id,
                            "source": src,
                            "sample_id": sample_id,
                            "fs": fs,
                            "sig_len": sig_len,
                            "snr_score": float(snr),
                            "elapsed_sec": float(elapsed),
                            "debug_dir": str((out_dir / "debug" / sample_id).resolve()) if args.save_debug else "",
                            "error": "",
                        }
                    )
                    f.flush()
                    done_sample_ids.add(sample_id)
                    processed += 1
                    print(f"[train_eval] {sample_id}: snr={snr:.3f} time={elapsed:.2f}s")

                except KeyboardInterrupt:
                    print("[train_eval] interrupted by user; partial results are saved.")
                    return
                except Exception as e:
                    elapsed = time.perf_counter() - start_t
                    writer.writerow(
                        {
                            "train_id": train_id,
                            "source": src,
                            "sample_id": sample_id,
                            "fs": fs,
                            "sig_len": sig_len,
                            "snr_score": "",
                            "elapsed_sec": float(elapsed),
                            "debug_dir": str((out_dir / "debug" / sample_id).resolve()) if args.save_debug else "",
                            "error": f"{type(e).__name__}: {e}",
                        }
                    )
                    f.flush()
                    done_sample_ids.add(sample_id)
                    processed += 1
                    errors += 1
                    print(f"[warn] {sample_id}: {type(e).__name__}: {e} time={elapsed:.2f}s")

    print(
        f"[train_eval] done: wrote/updated {results_path} (processed={processed}, skipped={skipped}, debug_backfilled={debug_backfilled}, preds_backfilled={preds_backfilled}, errors={errors})"
    )


if __name__ == "__main__":
    main()
