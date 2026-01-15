# ECG Segmentation Training - Complete Documentation

## Overview
Train a U-Net segmentation model to improve ECG signal extraction quality from 22 dB SNR to 25+ dB.

## Current Status
- ✅ Pipeline created: rectification + Sauvola binarization + mask generation
- ✅ Dimensions optimized: 4032×4352 (divisible by 32)
- ✅ Multi-class segmentation: 4 row classes (64, 128, 192, 255)
- ✅ 3× vertical scaling for better mV sensitivity (236.4 px/mV)
- ✅ 3-pixel horizontal shift for alignment
- 🔄 Dataset building: Target 100 samples for initial training

## Dataset Specifications

### Image Dimensions
- **Input**: Sauvola binarized ECG (4032×4352, binary 0/255)
- **Mask**: Multi-class segmentation (4032×4352, values: 0, 64, 128, 192, 255)
- **Cropping**: Top 356 rows removed (header/metadata)
- **Scaling**: Y×3 (mV sensitivity), X×2 (resolution)

### Coordinate System
```python
# Original coordinates (after Stage 1)
original_height = 1700
original_width = 2200

# After cropping
crop_top = 356
crop_width = 2176
cropped_height = 1696 - 356 = 1340

# After scaling
final_height = 4032  # (close to 1340×3, adjusted to be divisible by 32)
final_width = 4352   # 2176×2

# Row baselines (in original coordinates)
zero_mv_orig = [703.5, 987.5, 1271.5, 1531.5]

# Row baselines (in final coordinates after crop + scale)
zero_mv_final = [(y - 356) × 3 for y in zero_mv_orig]
# = [1042.5, 1894.5, 2746.5, 3526.5]

# Vertical scale
mv_to_pixel = 78.8 × 3 = 236.4 px/mV

# Horizontal alignment
t0_final = int((235 × 2176 / 4352) × 2) + 3 = 120 pixels (3px shift for alignment)
signal_width_final = int((3926 × 2176 / 4352) × 2) = 3926 pixels
```

### Multi-Class Mask Values
- **0** = Background (black)
- **64** = Row 0 signals (Lead I, aVR, V1, V4)
- **128** = Row 1 signals (Lead II-short, aVL, V2, V5)
- **192** = Row 2 signals (Lead III, aVF, V3, V6)
- **255** = Row 3/4 signals (Lead II rhythm strip - full 10s)

### Signal Lengths
- **Rows 0-2**: 1250 samples (1.25s per lead)
- **Row 3**: Full Lead II rhythm strip, up to 5000 samples (5s)

## File Structure
```
segmentation_task/
├── rectification.py          # Stage 0+1 rectification + Sauvola
├── create_masks.py            # Multi-class mask generation
├── build_dataset.py           # Dataset builder (tracks processed samples)
├── test_sample_7663343.py     # Test script
├── seg_training.md            # This documentation
├── dataset/
│   ├── images/                # Sauvola binarized (4032×4352)
│   ├── masks/                 # Multi-class masks (4032×4352)
│   ├── processed_samples.txt  # List of completed samples
│   └── dataset_info.txt       # Dataset metadata
└── data_segmentation/         # Test outputs
```

## Pipeline Commands

### 1. Build Dataset (100 samples)
```bash
cd D:\89_courses\Kaggle\ECG_PHYSIO_KAGGLE\segmentation_task
D:/89_courses/Kaggle/ECG_PHYSIO_KAGGLE/.venv/Scripts/python.exe build_dataset.py --limit 100
```

### 2. Resume Building (if interrupted)
```bash
# Continues from where it left off (checks processed_samples.txt)
python build_dataset.py --limit 100
```

### 3. Build More Samples
```bash
# Build next 100 samples
python build_dataset.py --limit 200

# Build all remaining
python build_dataset.py
```

### 4. Test Single Sample
```bash
python test_sample_7663343.py
```

## Training Strategy

### Model Architecture
```python
# U-Net with ResNet34 encoder
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=1,           # Grayscale Sauvola input
    classes=5,               # 5 classes (0=bg, 64=row0, 128=row1, 192=row2, 255=row3)
    activation=None          # Use raw logits with CrossEntropyLoss
)
```

### Loss Function
```python
# Multi-class segmentation loss
loss = 0.5 * CrossEntropyLoss() + 0.5 * DiceLoss(mode='multiclass')
```

### Training Parameters
- **Batch size**: 2-4 (4032×4352 is large)
- **Learning rate**: 1e-4 (Adam optimizer)
- **Epochs**: 50-100
- **Augmentation**:
  - Horizontal flip: 50%
  - Brightness jitter: ±10%
  - Random Y-scale: 0.9-1.1× (optional, already have 3× base scale)

### Expected Performance
- **Current SNR**: ~22 dB
- **Target SNR**: 25+ dB (2-4 dB improvement)
- **Training time**: ~30-60 minutes per epoch on GPU

## Key Implementation Details

### Why 3× Y-Scaling?
- Original: 78.8 px/mV (standard ECG calibration)
- Scaled: 236.4 px/mV (3× better amplitude resolution)
- **Benefit**: Captures small signal variations better, improves SNR

### Why 3-Pixel Horizontal Shift?
- Empirical alignment correction between Sauvola and mask
- Compensates for rounding differences in coordinate transformations
- Without shift: signals appear ~3px misaligned

### Why Multi-Class (Not Binary)?
- Each row has different characteristics:
  - Row 0-2: Short segments (1.25s each)
  - Row 3: Long rhythm strip (5s)
- Row-specific predictions help model learn context
- Can ensemble predictions or use row 3 to anchor timing

### Why Crop Top 356 Rows?
- Removes header/metadata region
- Focuses on signal-only area (rows at y=703.5, 987.5, 1271.5, 1531.5)
- After cropping: signals start at more reasonable y-coordinates

## Critical Values Reference

```python
# For mask generation (create_masks.py)
crop_top = 356
crop_width = 2176
y_scale = 3.0
x_scale = 2.0
final_height = 4032
final_width = 4352
mv_to_pixel = 78.8 * 3.0 = 236.4
t0_final = 120  # includes 3px shift
signal_width_final = 3926
zero_mv_final = [1042.5, 1894.5, 2746.5, 3526.5]
row_class_values = [64, 128, 192, 255]
line_thickness = 2
```

## Troubleshooting

### Issue: Mask doesn't align with Sauvola
- **Check**: Debug visualization overlay
- **Fix**: Adjust horizontal shift in `t0_final` calculation
- **Current**: +3 pixels works for sample 7663343-0001

### Issue: Model predicts blank masks
- **Cause**: Class imbalance (background >> signal pixels)
- **Fix**: Use weighted CrossEntropyLoss with higher weight for signal classes

### Issue: Poor SNR improvement
- **Check**: Are masks accurate? Verify on multiple samples
- **Try**: Increase line_thickness to 3-4 for thicker ground truth

### Issue: Out of GPU memory
- **Reduce**: Batch size to 1-2
- **Try**: Mixed precision training (fp16)
- **Alternative**: Crop images to 3840×4096 (still divisible by 32)

## Dataset Statistics (After 100 Samples)
```
Total samples: 100
Image files: dataset/images/*.png
Mask files: dataset/masks/*.png
Processed list: dataset/processed_samples.txt

Check with:
ls dataset/images/ | wc -l   # Should show 100
ls dataset/masks/ | wc -l    # Should show 100
```

## Next Steps After Dataset Built

1. **Verify dataset quality**: Spot-check 5-10 random samples
2. **Split dataset**: 80% train, 20% validation
3. **Create DataLoader**: PyTorch dataset class
4. **Train baseline model**: U-Net with default hyperparameters
5. **Evaluate SNR**: Compare predictions vs ground truth
6. **Iterate**: Adjust loss weights, augmentation, architecture

## Model Training Script Outline

```python
# train_segmentation.py (to be created)
import torch
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset, DataLoader

class ECGSegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.images = sorted(glob(f"{image_dir}/*.png"))
        self.masks = sorted(glob(f"{mask_dir}/*.png"))
        self.transform = transform
    
    def __getitem__(self, idx):
        image = cv2.imread(self.images[idx], 0) / 255.0  # Normalize
        mask = cv2.imread(self.masks[idx], 0)
        # Convert mask values [0,64,128,192,255] to class indices [0,1,2,3,4]
        mask = (mask / 64).astype(np.uint8)
        return torch.FloatTensor(image).unsqueeze(0), torch.LongTensor(mask)

# Model
model = smp.Unet('resnet34', in_channels=1, classes=5)

# Loss
criterion = lambda pred, target: (
    0.5 * F.cross_entropy(pred, target) +
    0.5 * dice_loss(pred, target)
)

# Training loop
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
for epoch in range(100):
    for images, masks in train_loader:
        optimizer.zero_grad()
        preds = model(images)
        loss = criterion(preds, masks)
        loss.backward()
        optimizer.step()
```

## Contact & Context
- **Goal**: Improve ECG signal extraction SNR from 22 to 25+ dB
- **Method**: Train segmentation model to directly extract signals from binarized images
- **Dataset**: PhysioNet ECG images with ground truth CSV signals
- **Hardware**: CUDA available for training
- **Framework**: PyTorch + segmentation_models_pytorch

---
**Last Updated**: 2026-01-15
**Status**: Ready to build 100-sample training dataset
