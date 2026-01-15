
# pyright: reportMissingImports=false

import argparse
import csv
import gc
import sys
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Make hengck23 modules importable
THIS_DIR = Path("__file__").resolve().parent
HENGCK_DIR = THIS_DIR / "hengck23-submit-physionet"
if str(HENGCK_DIR) not in sys.path:
	sys.path.insert(0, str(HENGCK_DIR))

import stage0_common as s0c  # noqa: E402
import stage1_common as s1c  # noqa: E402
import stage2_common as s2c  # noqa: E402
from stage0_model import Net as Stage0Net  # noqa: E402
from stage1_model import Net as Stage1Net  # noqa: E402
from stage2_model import MyCoordUnetDecoder, encode_with_resnet  # noqa: E402
from postprocess.thresholding import sauvola_binarize

LEADS_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def change_color(image_rgb: np.ndarray) -> np.ndarray:
	"""Contrast enhancement used by the notebook before stage0."""
	hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
	h, s, v = cv2.split(hsv)

	v_denoised = cv2.fastNlMeansDenoising(v, h=5.46)

	std = float(np.std(v_denoised))
	clip_limit = max(1.0, min(3.5, 2.0 + std / 25))
	clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
	v_enhanced = clahe.apply(v_denoised)

	hsv_enhanced = cv2.merge([h, s, v_enhanced])
	return cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2RGB)


def series_dict(series_4row: np.ndarray) -> dict[str, np.ndarray]:
	"""Convert (4, L) series into dict of 12 leads.

	First 3 rows are split into 4 chunks each (short leads), 4th row is full lead II.
	"""
	series_4row = np.asarray(series_4row)

	if series_4row.ndim == 3:
		series_4row = series_4row[0]
	if series_4row.shape[0] != 4 and series_4row.shape[1] == 4:
		series_4row = series_4row.T

	if series_4row.shape[0] != 4:
		raise ValueError(f"[series_dict] Expected (4, L), got {series_4row.shape}")

	names = [
		["I", "aVR", "V1", "V4"],
		["II", "aVL", "V2", "V5"],
		["III", "aVF", "V3", "V6"],
	]

	out: dict[str, np.ndarray] = {}
	for row_idx in range(3):
		splits = np.array_split(series_4row[row_idx], 4)
		for lead, arr in zip(names[row_idx], splits):
			out[lead] = np.asarray(arr, dtype=np.float32)

	# overwrite II with long lead II (rhythm strip)
	out["II"] = np.asarray(series_4row[3], dtype=np.float32)
	return out


def _strip_prefix_from_state_dict(state_dict: dict, prefix: str) -> dict:
	if not any(k.startswith(prefix) for k in state_dict.keys()):
		return state_dict
	return {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}


def load_state_dict_flexible(model: torch.nn.Module, weight_path: Path, device: torch.device) -> None:
	obj = torch.load(str(weight_path), map_location=device)

	# Common formats: state_dict, {'state_dict': ...}, {'model': ...}, etc.
	if isinstance(obj, dict):
		if "state_dict" in obj and isinstance(obj["state_dict"], dict):
			state = obj["state_dict"]
		elif "model" in obj and isinstance(obj["model"], dict):
			state = obj["model"]
		elif "model_state_dict" in obj and isinstance(obj["model_state_dict"], dict):
			state = obj["model_state_dict"]
		else:
			# might already be a state dict
			state = obj
	else:
		state = obj

	if not isinstance(state, dict):
		raise ValueError(f"Unrecognized checkpoint format in {weight_path}")

	# Some checkpoints save nested keys or DataParallel weights
	state = _strip_prefix_from_state_dict(state, "module.")

	missing, unexpected = model.load_state_dict(state, strict=False)
	if missing or unexpected:
		print(f"[weights] Loaded {weight_path.name} with missing={len(missing)} unexpected={len(unexpected)}")


class Net3(torch.nn.Module):
	"""Stage2 segmentation net (4-channel) used in the notebook."""

	def __init__(self, pretrained: bool = True):
		super().__init__()
		import timm

		encoder_dim = [64, 128, 256, 512]
		decoder_dim = [128, 64, 32, 16]

		self.encoder = timm.create_model(
			model_name="resnet34.a3_in1k",
			pretrained=pretrained,
			in_chans=3,
			num_classes=0,
			global_pool="",
		)

		self.decoder = MyCoordUnetDecoder(
			in_channel=encoder_dim[-1],
			skip_channel=encoder_dim[:-1][::-1] + [0],
			out_channel=decoder_dim,
			scale=[2, 2, 2, 2],
		)

		self.pixel = torch.nn.Conv2d(decoder_dim[-1], 4, 1)

	def forward(self, image: torch.Tensor) -> torch.Tensor:
		encode = encode_with_resnet(self.encoder, image)
		last, _ = self.decoder(feature=encode[-1], skip=encode[:-1][::-1] + [None])
		pixel = self.pixel(last)
		return pixel


def contrast_stretch_0_255(img: np.ndarray) -> np.ndarray:
    """
    Contrast-stretch to [0,255] by subtracting min and scaling by (max-min).
    Works for grayscale (H,W) or color (H,W,C). Returns uint8.
    """
    x = img.astype(np.float32, copy=False)
    mn = float(50)
    mx = float(x.max())
    if mx <= mn + 1e-12:
        return np.zeros_like(img, dtype=np.uint8)

    x = (x - mn) * (255.0 / (mx - mn))
    return np.clip(x, 0, 255).astype(np.uint8)

def preprocess_image_for_stage2(image_rgb: np.ndarray) -> np.ndarray:
	hsv_img = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
	v_channel = hsv_img[:, :, 2]

	# apply contrast stretching
	v_contrast = contrast_stretch_0_255(v_channel)
	# apply sauvola binarization
	v_binarized = sauvola_binarize(v_contrast, radius=15, k=0.0)
	v_binarized = cv2.cvtColor(v_binarized, cv2.COLOR_GRAY2RGB)
	return v_binarized


class PhysioPipeline:
	def __init__(self, device: str, use_amp: bool = False):
		self.device_str = device
		self.device = torch.device(device)
		self.use_amp = bool(use_amp)

		self.stage0_net: Stage0Net | None = None
		self.stage1_net: Stage1Net | None = None
		self.stage2_net: Net3 | None = None

		# stage2 constants (from notebook)
		self.x0, self.x1 = 0, 2176
		self.y0, self.y1 = 0, 1696
		self.zero_mv = [703.5, 987.5, 1271.5, 1531.5]
		self.mv_to_pixel = 78.8
		self.t0, self.t1 = 235, 4161

		# optional smoothing
		try:
			from scipy.signal import savgol_filter  # type: ignore

			self._savgol_filter = savgol_filter
		except Exception:
			self._savgol_filter = None

	def _autocast_ctx(self):
		# Notebook uses autocast with dtype=float32 (effectively disabled).
		# Keep default behavior matching notebook; allow opt-in fp16 for speed.
		if self.use_amp and self.device.type == "cuda" and torch.cuda.is_available():
			return torch.amp.autocast("cuda", dtype=torch.float16)
		return nullcontext()

	def load_models(self, stage0_w: Path, stage1_w: Path, stage2_w: Path) -> None:
		self.stage0_net = Stage0Net(pretrained=False)
		self.stage0_net = s0c.load_net(self.stage0_net, str(stage0_w))
		self.stage0_net.to(self.device)
		self.stage0_net.eval()

		self.stage1_net = Stage1Net(pretrained=False)
		self.stage1_net = s1c.load_net(self.stage1_net, str(stage1_w))
		self.stage1_net.to(self.device)
		self.stage1_net.eval()

		self.stage2_net = Net3(pretrained=False).to(self.device)
		load_state_dict_flexible(self.stage2_net, stage2_w, self.device)
		self.stage2_net.eval()

	@torch.inference_mode()
	def run_stage0(self, img_bgr: np.ndarray) -> np.ndarray:
		assert self.stage0_net is not None

		img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
		img_for_model = change_color(img_rgb)
		batch = s0c.image_to_batch(img_for_model)

		with self._autocast_ctx():
			output = self.stage0_net(batch)

		rotated, keypoint = s0c.output_to_predict(img_rgb, batch, output)
		normalised, _, _ = s0c.normalise_by_homography(rotated, keypoint)
		return normalised

	@torch.inference_mode()
	def run_stage1(self, stage0_img_rgb: np.ndarray) -> np.ndarray:
		assert self.stage1_net is not None

		image = stage0_img_rgb
		batch = {
			"image": torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0)
		}

		with self._autocast_ctx():
			output = self.stage1_net(batch)

		gridpoint_xy, _ = s1c.output_to_predict(image, batch, output)
		rectified = s1c.rectify_image(image, gridpoint_xy)
		return rectified

	@torch.inference_mode()
	def run_stage2(self, stage1_img_rgb: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
		assert self.stage2_net is not None

		# add the contrast enhancement step from the notebook and sauvola binarization
		img = preprocess_image_for_stage2(stage1_img_rgb)


		img = img[self.y0 : self.y1, self.x0 : self.x1]
		img = (img / 255.0).astype(np.float32)

		# Resize like notebook (bilinear). Use PyTorch to stay closer to torchvision's behavior.
		batch = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).unsqueeze(0).float()
		batch = batch.to(self.device)
		batch = F.interpolate(batch, size=(1696, 4352), mode="bilinear", align_corners=False)

		with self._autocast_ctx():
			output = self.stage2_net(batch)

		pixel = torch.sigmoid(output).float().cpu().numpy()[0]  # (4,H,W)

		pixel_crop = pixel[:, :, self.t0 : self.t1]
		series_in_pixel = s2c.pixel_to_series(pixel_crop, self.zero_mv, length)
		series = (np.array(self.zero_mv, dtype=np.float32).reshape(4, 1) - series_in_pixel) / float(
			self.mv_to_pixel
		)

		# Smooth like notebook (best-effort)
		if self._savgol_filter is not None and series.shape[1] >= 7:
			for i in range(4):
				series[i] = self._savgol_filter(series[i], window_length=7, polyorder=2)

		return pixel, series

	def predict_lead_dict(self, image_path: Path, lead_ii_length: int) -> dict[str, np.ndarray]:
		img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
		if img_bgr is None:
			raise FileNotFoundError(image_path)

		s0 = self.run_stage0(img_bgr)
		s1 = self.run_stage1(s0)
		_, series_4row = self.run_stage2(s1, lead_ii_length)
		return series_dict(series_4row)


def parse_args() -> argparse.Namespace:
	ap = argparse.ArgumentParser(description="Run ECG digitization pipeline and write submission CSV")
	ap.add_argument(
		"--meta-csv",
		type=str,
		required=True,
		help="Path to test metadata CSV with columns: id, lead, fs, number_of_rows",
	)
	ap.add_argument(
		"--images-dir",
		type=str,
		required=True,
		help="Directory containing test images named <id>.png",
	)
	ap.add_argument(
		"--output-csv",
		type=str,
		default="predictions.csv",
		help="Output submission path (id,value)",
	)
	ap.add_argument(
		"--device",
		type=str,
		default="cuda" if torch.cuda.is_available() else "cpu",
		help="Torch device string, e.g. cuda, cuda:0, or cpu",
	)
	ap.add_argument(
		"--amp",
		action="store_true",
		help="Enable fp16 autocast on CUDA (faster, may slightly change outputs)",
	)
	ap.add_argument(
		"--per-image-dir",
		type=str,
		default="",
		help="Optional directory to also write one submission CSV per image (<id>.csv)",
	)
	ap.add_argument(
		"--stage0-weight",
		type=str,
		default=str(HENGCK_DIR / "weight" / "stage0-last.checkpoint.pth"),
	)
	ap.add_argument(
		"--stage1-weight",
		type=str,
		default=str(HENGCK_DIR / "weight" / "stage1-last.checkpoint.pth"),
	)
	ap.add_argument(
		"--stage2-weight",
		type=str,
		default=str(THIS_DIR / "physio-seg-public-pytorch-net3_009_4200-v1" / "iter_0004200.pt"),
	)
	ap.add_argument("--limit", type=int, default=0, help="Only run first N ids (0 = all)")
	return ap.parse_args()


def main() -> None:
	args = parse_args()

	meta_csv = Path(args.meta_csv)
	images_dir = Path(args.images_dir)
	out_csv = Path(args.output_csv)

	if not meta_csv.exists():
		raise FileNotFoundError(meta_csv)
	if not images_dir.exists():
		raise FileNotFoundError(images_dir)

	df = pd.read_csv(meta_csv)
	required_cols = {"id", "lead", "number_of_rows"}
	missing = required_cols - set(df.columns)
	if missing:
		raise ValueError(f"meta-csv missing columns: {sorted(missing)}")

	df["id"] = df["id"].astype(str)

	pipeline = PhysioPipeline(device=args.device, use_amp=bool(args.amp))
	pipeline.load_models(Path(args.stage0_weight), Path(args.stage1_weight), Path(args.stage2_weight))

	groups = list(df.groupby("id"))
	if args.limit and args.limit > 0:
		groups = groups[: args.limit]

	out_csv.parent.mkdir(parents=True, exist_ok=True)

	per_image_dir: Path | None = None
	if args.per_image_dir:
		per_image_dir = Path(args.per_image_dir)
		per_image_dir.mkdir(parents=True, exist_ok=True)

	print(f"[predict] Writing: {out_csv}")
	with out_csv.open("w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(["id", "value"])

		for idx, (sample_id, g) in enumerate(groups, start=1):
			sample_id = str(sample_id)
			image_path = images_dir / f"{sample_id}.png"

			per_image_writer = None
			per_image_handle = None
			if per_image_dir is not None:
				per_image_path = per_image_dir / f"{sample_id}.csv"
				per_image_handle = per_image_path.open("w", newline="")
				per_image_writer = csv.writer(per_image_handle)
				per_image_writer.writerow(["id", "value"])

			# Lead II length (fallback to max if missing)
			try:
				lead_ii_len = int(g.loc[g["lead"] == "II", "number_of_rows"].iloc[0])
			except Exception:
				lead_ii_len = int(g["number_of_rows"].max())

			try:
				d_series = pipeline.predict_lead_dict(image_path, lead_ii_len)
			except Exception as e:
				print(f"[warn] {sample_id}: prediction failed ({type(e).__name__}: {e}); writing zeros")
				d_series = {lead: np.zeros(lead_ii_len, dtype=np.float32) for lead in LEADS_ORDER}

			try:
				for row in g.itertuples(index=False):
					lead = str(getattr(row, "lead"))
					n = int(getattr(row, "number_of_rows"))

					s = d_series.get(lead)
					if s is None:
						s = np.zeros(n, dtype=np.float32)
					else:
						s = np.asarray(s, dtype=np.float32)
						if len(s) != n:
							x_old = np.linspace(0, 1, len(s), dtype=np.float32)
							x_new = np.linspace(0, 1, n, dtype=np.float32)
							s = np.interp(x_new, x_old, s).astype(np.float32)

					for x in range(n):
						row_id = f"{sample_id}_{x}_{lead}"
						val = float(s[x])
						writer.writerow([row_id, val])
						if per_image_writer is not None:
							per_image_writer.writerow([row_id, val])
			finally:
				if per_image_handle is not None:
					per_image_handle.close()

			if idx % 50 == 0:
				gc.collect()
				if torch.cuda.is_available():
					torch.cuda.empty_cache()
				print(f"[predict] processed {idx}/{len(groups)}")


if __name__ == "__main__":
	main()

