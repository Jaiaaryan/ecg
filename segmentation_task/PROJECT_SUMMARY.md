# ECG Segmentation Task Pipeline - Project Summary

## Overview

This modular pipeline performs ECG image rectification (Stage 0 & 1) and creates segmentation masks from ground truth data. It's designed to improve segmentation quality and address poor SNR (Signal-to-Noise Ratio) issues identified in the existing pipeline.

## Key Features

✅ **Modular Design**: Each component can be used independently
✅ **Command-Line Interface**: All scripts accessible via CLI
✅ **No Modifications to Stable Code**: Doesn't touch `hengck23-submit-physionet/` files
✅ **Batch Processing**: Process single samples or entire datasets
✅ **Debug Mode**: Save intermediate results for analysis
✅ **Configurable**: Easy to customize via `config.py`

## Project Structure

```
segmentation_task/
├── main.py                 # Main orchestrator - calls other modules
├── rectification.py        # Stage 0 & 1 rectification (CLI accessible)
├── create_masks.py         # Segmentation mask creation (CLI accessible)
├── config.py              # Configuration settings
├── utils.py               # Utility functions
├── test_pipeline.py       # Quick test script
├── requirements.txt       # Python dependencies
├── README.md             # Full documentation
├── QUICK_START.md        # Quick start guide
├── sample_list.txt       # Example sample list
├── __init__.py           # Package initialization
├── output/               # Rectified images output
├── masks/                # Segmentation masks output
└── (generated at runtime):
    ├── test_output/      # Test outputs
    └── test_masks/       # Test masks
```

## Core Modules

### 1. rectification.py
**Purpose**: Performs Stage 0 and Stage 1 image rectification

**Stage 0**: 
- Detects keypoints and rotation
- Applies homography normalization
- Output: 1152x1440 normalized image

**Stage 1**:
- Detects grid lines and intersection points
- Creates dense grid mapping
- Applies rectification
- Output: 1700x2200 rectified image

**CLI Usage**:
```bash
python rectification.py \
    --image_path <input_image> \
    --save_path <output_image> \
    [--stage0_weight <path>] \
    [--stage1_weight <path>] \
    [--debug]
```

### 2. create_masks.py
**Purpose**: Creates binary segmentation masks from ground truth CSV

**Features**:
- Reads ECG signals from CSV (12 leads)
- Layouts in standard ECG format (3x4 grid + rhythm strip)
- Draws signals as white lines on black background
- Matches rectified image dimensions

**CLI Usage**:
```bash
python create_masks.py \
    --csv_path <ground_truth_csv> \
    --save_path <output_mask> \
    [--reference_image <rectified_image>] \
    [--height 1700] \
    [--width 2200] \
    [--line_thickness 2] \
    [--simple]
```

### 3. main.py
**Purpose**: Orchestrates the entire pipeline

**Features**:
- Process single sample, list, or all samples
- Calls rectification and mask creation via subprocess
- Generates processing summary CSV
- Supports debug mode

**CLI Usage**:
```bash
# Single sample
python main.py --sample_id 1006427285 --source 0001

# Multiple samples
python main.py --sample_list samples.txt

# All samples (with limit)
python main.py --process_all --limit 50

# With debug
python main.py --sample_id 1006427285 --source 0001 --debug
```

## Data Flow

```
Input ECG Image
    ↓
[Stage 0: Rotation & Keypoint Detection]
    ↓
Normalized Image (1152x1440)
    ↓
[Stage 1: Grid Detection & Rectification]
    ↓
Rectified Image (1700x2200)  →  [Saved to output/]
    ↓
Ground Truth CSV
    ↓
[Mask Creation]
    ↓
Segmentation Mask (1700x2200)  →  [Saved to masks/]
```

## Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Test pipeline**:
   ```bash
   python test_pipeline.py
   ```

3. **Process samples**:
   ```bash
   python main.py --sample_id 1006427285 --source 0001
   ```

## Use Cases

### Use Case 1: Generate Training Data for Segmentation Model
```bash
# Process all training samples
python main.py --process_all

# Outputs:
# - output/*: Rectified ECG images (inputs)
# - masks/*: Segmentation masks (labels)
# Train U-Net or similar model with these pairs
```

### Use Case 2: Debug Poor Segmentation
```bash
# Process with debug mode
python main.py --sample_id <poor_snr_sample> --source <source> --debug

# Check debug/ folder for intermediate results
# Compare with ground truth to identify issues
```

### Use Case 3: Rectify Images Only
```bash
# Use rectification module standalone
python rectification.py \
    --image_path input.png \
    --save_path output.png \
    --debug
```

### Use Case 4: Create Masks for Custom Data
```bash
# Use mask creation module standalone
python create_masks.py \
    --csv_path custom_data.csv \
    --save_path custom_mask.png \
    --reference_image custom_rectified.png \
    --simple
```

## Configuration

Key settings in `config.py`:

- **Model Weights**: Paths to Stage 0 and Stage 1 models
- **Image Dimensions**: Standard sizes for each stage
- **ECG Parameters**: Sampling rate, pixels per mV/sec
- **Mask Parameters**: Line thickness, margins, layout

## Dependencies

- PyTorch (for model inference)
- OpenCV (for image processing)
- NumPy (for numerical operations)
- Pandas (for CSV handling)
- cc3d (for connected components)
- scipy (for interpolation)

## Why This Approach?

1. **Modularity**: Each script can be called independently, making it easy to integrate into different workflows

2. **Stability**: Doesn't modify existing stable code in `hengck23-submit-physionet/`

3. **Flexibility**: Command-line interface allows easy automation and batch processing

4. **Debugging**: Debug mode saves intermediate results for analysis

5. **Scalability**: Can process individual samples or entire datasets

6. **Ground Truth Alignment**: Creates masks that align with rectified images for proper segmentation training

## Expected Improvements

By using this pipeline to train a segmentation model:

1. **Better Signal Extraction**: More accurate pixel-to-series conversion
2. **Improved SNR**: Better signal-to-noise ratio compared to current results
3. **Reduced Artifacts**: Cleaner signals with less noise
4. **Consistent Performance**: More uniform results across different ECG types

## Next Steps After Setup

1. **Generate Dataset**:
   ```bash
   python main.py --process_all
   ```

2. **Train Segmentation Model**:
   - Input: Rectified images from `output/`
   - Labels: Masks from `masks/`
   - Architecture: U-Net, DeepLabV3, or similar

3. **Evaluate Model**:
   - Compare SNR with `train_data_all_predictions_state/results.csv`
   - Identify improvement areas

4. **Integrate into Main Pipeline**:
   - Replace Stage 2 with trained segmentation model
   - Test on validation set
   - Deploy if SNR improves

## Support

For issues or questions:
1. Check README.md for detailed documentation
2. Check QUICK_START.md for common usage examples
3. Run `test_pipeline.py` to verify setup
4. Review config.py for customization options

## Version

**Version**: 1.0.0
**Created**: For ECG Physionet Kaggle Competition
**Purpose**: Improve segmentation quality and SNR
