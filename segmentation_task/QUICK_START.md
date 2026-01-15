# Quick Start Guide

## Installation

```bash
cd segmentation_task
pip install -r requirements.txt
```

## Quick Test

Test the pipeline on one sample:

```bash
python test_pipeline.py
```

This will:
1. Verify model weights exist
2. Find a sample in your data directory
3. Run the full pipeline (rectification + mask creation)
4. Create debug visualizations
5. Show you example commands for further use

## Common Usage Examples

### Example 1: Process a Single Sample

```bash
python main.py --sample_id 1006427285 --source 0001
```

Output:
- Rectified image: `output/1006427285-0001.png`
- Segmentation mask: `masks/1006427285-0001.png`

### Example 2: Process Multiple Samples

Create `my_samples.txt`:
```
1006427285,0001
1006427285,0003
1006867983,0001
```

Run:
```bash
python main.py --sample_list my_samples.txt
```

### Example 3: Process with Debug Mode

```bash
python main.py --sample_id 1006427285 --source 0001 --debug
```

Debug output in `output/debug/`:
- `*_stage0_normalized.png`: After stage 0 normalization
- `*_gridpoint_xy.npy`: Grid point mapping

### Example 4: Batch Process First 50 Samples

```bash
python main.py --process_all --limit 50
```

Results saved to `output/processing_results.csv`

## Module-by-Module Usage

### 1. Rectification Only

```bash
python rectification.py \
    --image_path ../data/train/1006427285/1006427285-0001.png \
    --save_path ./my_rectified.png \
    --debug
```

### 2. Mask Creation Only

```bash
python create_masks.py \
    --csv_path ../data/train/1006427285/1006427285.csv \
    --save_path ./my_mask.png \
    --reference_image ./my_rectified.png \
    --simple
```

## Checking Results

After processing, check:

1. **Rectified Images**: `output/` directory
   - Should show straightened ECG with corrected grid
   
2. **Masks**: `masks/` directory
   - White ECG signal lines on black background
   - Should align with rectified images

3. **Summary**: `output/processing_results.csv`
   - Lists all processed samples with status

## Troubleshooting

### Problem: "Model weights not found"

**Solution**: Check paths in `config.py` or specify manually:

```bash
python main.py --sample_id 1006427285 --source 0001 \
    --stage0_weight ../hengck23-submit-physionet/weight/stage0-640x512-net-iter_0004200.pt \
    --stage1_weight ../physio-seg-public-pytorch-net3_009_4200-v1/iter_0004200.pt
```

### Problem: "CUDA out of memory"

**Solution**: The models run on CPU by default. If you're forcing CUDA, reduce batch size or process fewer samples at once.

### Problem: Masks don't align with rectified images

**Solution**: Always use `--reference_image` parameter when creating masks:

```bash
python create_masks.py \
    --csv_path data.csv \
    --save_path mask.png \
    --reference_image rectified.png \
    --simple
```

## Directory Structure After Running

```
segmentation_task/
├── output/
│   ├── 1006427285-0001.png          # Rectified images
│   ├── 1006427285-0003.png
│   ├── processing_results.csv        # Summary
│   └── debug/                        # Debug files (if --debug)
│       ├── 1006427285-0001_stage0_normalized.png
│       └── 1006427285-0001_gridpoint_xy.npy
├── masks/
│   ├── 1006427285-0001.png          # Segmentation masks
│   └── 1006427285-0003.png
└── ... (scripts)
```

## Next Steps

After generating rectified images and masks:

1. **Train Segmentation Model**:
   - Use rectified images as input
   - Use masks as ground truth
   - Train U-Net or similar architecture

2. **Extract Signals**:
   - Use trained model to segment ECG signals
   - Convert pixel positions to time series
   - This should improve SNR compared to current pipeline

3. **Compare Results**:
   - Compare new SNR with `train_data_all_predictions_state/results.csv`
   - Identify samples with most improvement

## Configuration

Edit `config.py` to customize:
- Data directories
- Model weight paths
- Image dimensions
- Mask creation parameters
- Lead layout

## Performance Tips

- Use `--limit` to process small batches first
- Enable `--debug` only when investigating specific samples
- Process samples in parallel using multiple terminal windows (different sample lists)
