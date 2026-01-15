# pyright: reportMissingImports=false

import argparse
import os
import shutil
from pathlib import Path

import pandas as pd

from postprocess.gt_pack import load_and_pack_container_csv


LEADS_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def hardlink_or_copy(src: Path, dst: Path, link_mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return

    if link_mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except Exception:
            # cross-device or permission errors
            pass

    shutil.copy2(src, dst)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Create a train_data folder that mirrors fake_data/test_fake structure: "
            "flat PNG files + a test.csv metadata file. Optionally pack GT using postprocess/gt_pack.py."
        )
    )
    ap.add_argument("--train-dir", type=str, default="data/train", help="Root train directory")
    ap.add_argument("--out-dir", type=str, default="train_data", help="Output folder to create")
    ap.add_argument("--limit-ids", type=int, default=0, help="Only process first N train ids (0=all)")
    ap.add_argument("--max-sources", type=int, default=0, help="Only process first N sources per id (0=all)")
    ap.add_argument("--link-mode", type=str, default="hardlink", choices=["hardlink", "copy"])
    ap.add_argument(
        "--pack-gt",
        action="store_true",
        help=(
            "Create out-dir/gt_packed/<id>_short.csv (short leads only) and <id>_ii.csv (full lead II). "
            "Lengths are chosen to match the prediction conventions: short leads are 2.5s, lead II is 10s."
        ),
    )
    ap.add_argument(
        "--fs-tgt",
        type=int,
        default=1000,
        help=(
            "Target fs for packing (only when --pack-gt). Use 1000 to match prediction lengths (short=2500, II=10000)."
        ),
    )
    ap.add_argument("--progress-every", type=int, default=25, help="Print progress every N train ids")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    train_dir = Path(args.train_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ids = sorted([p.name for p in train_dir.iterdir() if p.is_dir()])
    if args.limit_ids and args.limit_ids > 0:
        ids = ids[: args.limit_ids]

    if args.pack_gt:
        (out_dir / "gt_packed").mkdir(parents=True, exist_ok=True)

    meta_rows: list[dict] = []

    print(f"[make_train_data] found {len(ids)} train ids")

    for i, train_id in enumerate(ids, start=1):
        folder = train_dir / train_id
        gt_csv = folder / f"{train_id}.csv"
        if not gt_csv.exists():
            continue

        df_signal = pd.read_csv(gt_csv)
        # The submission/prediction convention is fixed-length at 1000 Hz.
        # Keep the structured train_data metadata consistent with that.
        fs = 1000
        sig_len = 10000
        short_len = 2500

        if args.pack_gt:
            packed = load_and_pack_container_csv(gt_csv, fs_tgt=int(args.fs_tgt))

            # Human-readable packed format:
            # - <id>_short.csv: 2.5s window for SHORT leads only (everything except II)
            # - <id>_ii.csv: full 10s lead II
            df_short = pd.DataFrame({lead: packed.leads[lead] for lead in LEADS_ORDER if lead != "II"})
            df_ii = pd.DataFrame({"II": packed.ii_full})

            df_short.to_csv(out_dir / "gt_packed" / f"{train_id}_short.csv", index=False)
            df_ii.to_csv(out_dir / "gt_packed" / f"{train_id}_ii.csv", index=False)

        sources = sorted({p.stem.split("-")[-1] for p in folder.glob(f"{train_id}-*.png")})
        if args.max_sources and args.max_sources > 0:
            sources = sources[: args.max_sources]

        for src in sources:
            sample_id = f"{train_id}-{src}"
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

        if args.progress_every and (i % int(args.progress_every) == 0):
            print(f"[make_train_data] processed {i}/{len(ids)} train ids")

    meta_csv = out_dir / "test.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)
    print(f"[make_train_data] wrote {meta_csv} with {len(meta_rows)} rows")


if __name__ == "__main__":
    main()
