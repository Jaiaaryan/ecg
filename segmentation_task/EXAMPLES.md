# Usage Examples

## Basic Examples

### 1. Test the Pipeline First
```bash
# Quick test on one sample
python test_pipeline.py
```

### 2. Process Single Sample
```bash
python main.py --sample_id 1006427285 --source 0001
```

### 3. Process with Debug
```bash
python main.py --sample_id 1006427285 --source 0001 --debug
```

## Batch Processing Examples

### 4. Process from Sample List
```bash
# Create sample_list.txt with your samples
python main.py --sample_list sample_list.txt
```

### 5. Process First N Samples
```bash
python main.py --process_all --limit 100
```

### 6. Process All Samples
```bash
# Warning: This may take a long time!
python main.py --process_all
```

## Advanced Batch Processing

### 7. Generate Training Dataset from Results CSV
```bash
# Process samples from existing results
python batch_process.py \
    --results_csv ../train_data_all_predictions_state/results.csv \
    --output_dir ./training_data/images \
    --mask_dir ./training_data/masks \
    --limit 500
```

### 8. Process Only Low SNR Samples
```bash
# Focus on samples with poor SNR
python batch_process.py \
    --results_csv ../train_data_all_predictions_state/results.csv \
    --low_snr_only \
    --limit 200 \
    --debug
```

## Module-Specific Examples

### 9. Rectification Only
```bash
python rectification.py \
    --image_path ../data/train/1006427285/1006427285-0001.png \
    --save_path ./rectified/1006427285-0001.png \
    --debug
```

### 10. Mask Creation Only
```bash
python create_masks.py \
    --csv_path ../data/train/1006427285/1006427285.csv \
    --save_path ./masks/1006427285-0001.png \
    --reference_image ./rectified/1006427285-0001.png \
    --simple
```

### 11. Custom Model Weights
```bash
python rectification.py \
    --image_path input.png \
    --save_path output.png \
    --stage0_weight /path/to/custom_stage0.pt \
    --stage1_weight /path/to/custom_stage1.pt
```

### 12. Custom Mask Dimensions
```bash
python create_masks.py \
    --csv_path data.csv \
    --save_path mask.png \
    --height 2000 \
    --width 2500 \
    --line_thickness 3
```

## Custom Directory Examples

### 13. Custom Data and Output Paths
```bash
python main.py \
    --sample_id 1006427285 \
    --source 0001 \
    --data_dir /custom/data/path \
    --output_dir /custom/output/path \
    --mask_dir /custom/mask/path
```

## Parallel Processing Examples

### 14. Process Different Sample Lists in Parallel
```bash
# Terminal 1
python main.py --sample_list samples_batch1.txt --output_dir output_batch1 --mask_dir masks_batch1

# Terminal 2
python main.py --sample_list samples_batch2.txt --output_dir output_batch2 --mask_dir masks_batch2

# Terminal 3
python main.py --sample_list samples_batch3.txt --output_dir output_batch3 --mask_dir masks_batch3
```

## Python API Examples

### 15. Using Pipeline in Python Script
```python
from pathlib import Path
from main import SegmentationPipeline

# Create pipeline
pipeline = SegmentationPipeline(
    data_dir='../data/train',
    output_dir='./output',
    mask_dir='./masks',
    debug=True
)

# Process single sample
result = pipeline.process_sample('1006427285', '0001')
print(f"Status: {result['status']}")
print(f"Rectified: {result['rectified_path']}")
print(f"Mask: {result['mask_path']}")

# Process multiple samples
results = pipeline.process_sample_list('samples.txt')
pipeline.print_summary(results)
```

### 16. Using Rectification in Python
```python
from rectification import process_image

rectified, gridpoint_xy = process_image(
    image_path='input.png',
    save_path='output.png',
    stage0_weight='../hengck23-submit-physionet/weight/stage0-640x512-net-iter_0004200.pt',
    stage1_weight='../physio-seg-public-pytorch-net3_009_4200-v1/iter_0004200.pt',
    debug=True
)
```

### 17. Using Mask Creation in Python
```python
from create_masks import create_mask_simple

mask = create_mask_simple(
    csv_path='data.csv',
    save_path='mask.png',
    reference_image_path='rectified.png',
    line_thickness=2
)
```

### 18. Using Utilities in Python
```python
from utils import (
    load_image,
    visualize_mask_overlay,
    create_debug_visualization,
    get_sample_info
)

# Load images
original = load_image('original.png')
rectified = load_image('rectified.png')
mask = load_image('mask.png', color_mode='GRAY')

# Create overlay
overlay = visualize_mask_overlay(rectified, mask, alpha=0.5)

# Create debug visualization
create_debug_visualization(original, rectified, mask, 'debug.png')

# Get sample information
info = get_sample_info('../data/train', '1006427285')
print(f"Images: {info['images']}")
```

## Workflow Examples

### 19. Complete Workflow for Model Training
```bash
# Step 1: Generate training dataset
python batch_process.py \
    --results_csv ../train_data_all_predictions_state/results.csv \
    --output_dir ./training_data/images \
    --mask_dir ./training_data/masks \
    --limit 1000

# Step 2: Check results
ls training_data/images/*.png | wc -l  # Count images
ls training_data/masks/*.png | wc -l   # Count masks

# Step 3: Train your segmentation model (external script)
# python train_segmentation_model.py --images training_data/images --masks training_data/masks

# Step 4: Evaluate and iterate
```

### 20. Debug Workflow for Poor SNR Sample
```bash
# Step 1: Identify poor SNR sample from results.csv
# Example: sample_id=1234567890, source=0001, snr_score=18.5

# Step 2: Process with debug mode
python main.py \
    --sample_id 1234567890 \
    --source 0001 \
    --debug

# Step 3: Check debug outputs
ls output/debug/1234567890-0001*

# Step 4: Visual inspection
# - Compare original vs rectified
# - Check mask alignment
# - Identify issues in gridpoint mapping

# Step 5: If needed, adjust parameters in config.py and reprocess
```

## Tips and Tricks

### 21. Process Samples in Chunks
```bash
# Process in chunks of 100
for i in {0..10}; do
    python main.py --process_all --limit 100
    # Move results to separate folders if needed
done
```

### 22. Monitor Processing
```bash
# Use with watch to monitor progress
watch -n 5 'ls output/*.png | wc -l'

# Or check processing_results.csv
tail -f output/processing_results.csv
```

### 23. Filter and Reprocess Failed Samples
```python
import pandas as pd

# Read results
df = pd.read_csv('output/processing_results.csv')

# Find failed samples
failed = df[df['status'] == 'error']

# Create new sample list
with open('failed_samples.txt', 'w') as f:
    for _, row in failed.iterrows():
        f.write(f"{row['sample_id']},{row['source']}\n")

# Reprocess
# python main.py --sample_list failed_samples.txt
```

## Common Issues and Solutions

### Issue: Out of Memory
```bash
# Solution: Process in smaller batches
python main.py --process_all --limit 50
```

### Issue: Model Weights Not Found
```bash
# Solution: Specify paths explicitly
python main.py --sample_id 1006427285 --source 0001 \
    --stage0_weight /full/path/to/stage0.pt \
    --stage1_weight /full/path/to/stage1.pt
```

### Issue: CSV Format Errors
```python
# Check CSV format
import pandas as pd
df = pd.read_csv('data.csv')
print(df.columns)  # Should include I, II, III, aVR, aVL, aVF, V1-V6
```

### Issue: Masks Don't Align
```bash
# Always use reference image
python create_masks.py \
    --csv_path data.csv \
    --save_path mask.png \
    --reference_image rectified.png \  # This is crucial!
    --simple
```
