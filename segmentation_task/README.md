# ECG Segmentation Task Pipeline

Modular pipeline for ECG image rectification and segmentation mask creation.

## Overview

This pipeline performs two main tasks:
1. **Stage 0 & 1 Rectification**: Corrects ECG image rotation and grid distortion
2. **Mask Creation**: Generates binary segmentation masks from ground truth CSV data

## Directory Structure

```
segmentation_task/
├── main.py              # Main orchestrator script
├── rectification.py     # Stage 0 & 1 rectification module
├── create_masks.py      # Segmentation mask generation module
├── output/              # Rectified images output
├── masks/               # Segmentation masks output
└── README.md            # This file
```

## Requirements

- Python 3.7+
- PyTorch
- OpenCV (cv2)
- NumPy
- Pandas
- cc3d
- scipy

Install dependencies:
```bash
pip install torch opencv-python numpy pandas connected-components-3d scipy
```

## Usage

### 1. Process a Single Sample

```bash
python main.py --sample_id 1006427285 --source 0001
```

### 2. Process Multiple Samples from a List

Create a text file `samples.txt` with format:
```
sample_id,source
1006427285,0001
1006427285,0003
1006867983,0001
```

Then run:
```bash
python main.py --sample_list samples.txt
```

### 3. Process All Samples in Directory

```bash
# Process all samples
python main.py --process_all

# Process first 10 samples only
python main.py --process_all --limit 10
```

### 4. Enable Debug Mode

Debug mode saves intermediate results (normalized images, gridpoint mappings):

```bash
python main.py --sample_id 1006427285 --source 0001 --debug
```

Debug files are saved in `output/debug/` directory.

### 5. Custom Paths

```bash
python main.py --sample_id 1006427285 --source 0001 \
    --data_dir ../data/train \
    --output_dir ./my_output \
    --mask_dir ./my_masks
```

## Module Usage (Standalone)

### Rectification Module

```bash
python rectification.py \
    --image_path ../data/train/1006427285/1006427285-0001.png \
    --save_path ./output/rectified.png \
    --debug
```

Parameters:
- `--image_path`: Input ECG image path
- `--save_path`: Output rectified image path
- `--stage0_weight`: Stage 0 model weights (optional)
- `--stage1_weight`: Stage 1 model weights (optional)
- `--debug`: Save debug information

### Mask Creation Module

```bash
python create_masks.py \
    --csv_path ../data/train/1006427285/1006427285.csv \
    --save_path ./masks/mask.png \
    --reference_image ./output/rectified.png \
    --simple
```

Parameters:
- `--csv_path`: Ground truth CSV file path
- `--save_path`: Output mask image path
- `--reference_image`: Reference rectified image for size matching
- `--height`: Mask height (default: 1700)
- `--width`: Mask width (default: 2200)
- `--line_thickness`: ECG signal line thickness (default: 2)
- `--simple`: Use simplified mask creation method

## Output

### Rectified Images
- Saved in `output/` directory
- Size: 1700 x 2200 pixels (standard rectified size)
- Format: PNG

### Segmentation Masks
- Saved in `masks/` directory
- Binary masks: ECG signals (white) on black background
- Same size as rectified images
- Format: PNG

### Processing Results
- `output/processing_results.csv`: Summary of all processed samples

## Pipeline Details

### Stage 0: Rotation and Normalization
1. Detect 9 keypoints on ECG image
2. Determine image rotation
3. Apply homography transformation for normalization
4. Output: 1152 x 1440 pixels normalized image

### Stage 1: Grid Rectification
1. Detect horizontal and vertical grid lines
2. Detect grid intersection points
3. Create dense grid mapping
4. Apply rectification transformation
5. Output: 1700 x 2200 pixels rectified image

### Mask Creation
1. Read ground truth ECG signals from CSV
2. Layout 12 leads in standard configuration
3. Draw signals as continuous lines
4. Add rhythm strip at bottom
5. Output: Binary segmentation mask

## Troubleshooting

### Model Weights Not Found
Ensure model weights are in the correct locations:
- Stage 0: `../hengck23-submit-physionet/weight/stage0-640x512-net-iter_0004200.pt`
- Stage 1: `../physio-seg-public-pytorch-net3_009_4200-v1/iter_0004200.pt`

Or specify custom paths:
```bash
python main.py --sample_id 1006427285 --source 0001 \
    --stage0_weight /path/to/stage0.pt \
    --stage1_weight /path/to/stage1.pt
```

### Image Not Found
Verify data directory structure:
```
data/train/
└── {sample_id}/
    ├── {sample_id}-{source}.png
    └── {sample_id}.csv
```

### Memory Issues
Process samples in smaller batches:
```bash
python main.py --process_all --limit 50
```

## Next Steps

After rectification and mask creation:
1. Train a segmentation model using rectified images and masks
2. Use trained model to extract ECG signals as pixel-to-series conversion
3. Improve SNR (signal-to-noise ratio) compared to current pipeline

## Notes

- This pipeline does NOT modify stable files in `hengck23-submit-physionet/`
- All code is modular and can be called independently
- Designed for improved segmentation quality to address poor SNR issues
