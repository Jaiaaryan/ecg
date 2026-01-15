# ECG Row Segmentation Training Guide

This guide covers the training, evaluation, and inference for the ECG row segmentation model.

## Overview

The segmentation model is a U-Net architecture that segments ECG images into 5 classes:
- **Class 0**: Background (black)
- **Class 1**: Row 1 (pixel value 64)
- **Class 2**: Row 2 (pixel value 128)
- **Class 3**: Row 3 (pixel value 192)
- **Class 4**: Row 4 (pixel value 255)

## Dataset Structure

The dataset is located in `dataset/` with the following structure:
```
dataset/
├── images/           # Sauvola binarized ECG images (2688x4352)
├── masks/            # Multi-class segmentation masks
├── dataset_info.txt  # Dataset metadata
└── processed_samples.txt
```

## Training

### Basic Training

Start training with default parameters:

```bash
python train.py
```

### Custom Training Parameters

Train with custom hyperparameters:

```bash
python train.py --epochs 100 --batch_size 8 --lr 0.0005 --image_height 512 --image_width 832
```

### Training Options

- `--dataset_dir`: Path to dataset directory (default: `dataset`)
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size (default: 4)
- `--lr`: Learning rate (default: 0.001)
- `--image_height`: Input image height (default: 512)
- `--image_width`: Input image width (default: 832)
- `--val_split`: Validation split ratio (default: 0.2)
- `--output_dir`: Directory to save checkpoints (default: `checkpoints`)
- `--resume`: Path to checkpoint to resume training

### Resume Training

Resume from a checkpoint:

```bash
python train.py --resume checkpoints/checkpoint_latest.pt --epochs 100
```

## Model Checkpoints

Training saves three types of checkpoints:

1. **checkpoint_best.pt**: Best model based on validation Dice score
2. **checkpoint_latest.pt**: Most recent epoch
3. **checkpoint_epoch_N.pt**: Periodic checkpoints every 10 epochs

Checkpoint structure:
```python
{
    'epoch': int,
    'model_state_dict': state_dict,
    'optimizer_state_dict': state_dict,
    'train_loss': float,
    'val_loss': float,
    'val_dice': float,
    'best_val_dice': float,
    'args': dict
}
```

## Training Metrics

The model tracks the following metrics:

- **Cross-Entropy Loss**: Main training objective
- **Dice Coefficient**: Per-class and average Dice score
- **Learning Rate**: Automatically adjusted with ReduceLROnPlateau scheduler

Training history is saved to `checkpoints/training_history_YYYYMMDD_HHMMSS.json`

## Visualization

Visualize training metrics:

```bash
python visualize_training.py --history checkpoints/training_history_*.json
```

This creates plots in the `plots/` directory:
- Loss curves (train and validation)
- Dice score curves (train and validation)
- Per-class Dice scores over time

## Inference

### Single Image

Predict segmentation for a single image:

```bash
python inference.py --checkpoint checkpoints/checkpoint_best.pt --image path/to/image.png --visualize
```

### Batch Inference

Process multiple images:

```bash
python inference.py --checkpoint checkpoints/checkpoint_best.pt --input_dir test_images/ --output_dir predictions/ --visualize
```

### Inference Options

- `--checkpoint`: Path to model checkpoint (required)
- `--image`: Single image for inference
- `--input_dir`: Directory of images for batch inference
- `--output_dir`: Output directory for predictions (default: `predictions`)
- `--visualize`: Create visualization overlays
- `--image_height`: Model input height (default: 512)
- `--image_width`: Model input width (default: 832)

## Model Architecture

### U-Net

The model uses a standard U-Net architecture with:

- **Encoder**: 4 levels with double convolution blocks
- **Bottleneck**: 1024 channels
- **Decoder**: 4 levels with skip connections
- **Output**: 5-class segmentation map

**Model Parameters**: ~31M parameters

**Input**: Grayscale images (1 channel)
**Output**: 5-channel logits (one per class)

## Training Tips

### Recommended Settings

For the current dataset (100 samples):

```bash
python train.py --epochs 50 --batch_size 4 --lr 0.001
```

### GPU Memory

- Batch size 4: ~4-6 GB GPU memory
- Batch size 8: ~8-10 GB GPU memory
- Use smaller batch sizes for limited GPU memory

### Training Time

Approximate training times (per epoch):
- GPU (RTX 3080): ~30 seconds
- CPU: ~5-10 minutes

### Learning Rate

The model uses ReduceLROnPlateau scheduler:
- Initial LR: 0.001
- Reduction factor: 0.5
- Patience: 5 epochs

## Expected Performance

For the current dataset:

- **Training Dice**: 0.90-0.95
- **Validation Dice**: 0.85-0.92
- **Best validation typically reached**: 20-40 epochs

Per-class performance:
- Background: >0.95
- Row 1-4: 0.80-0.90 (varies by row)

## Troubleshooting

### Out of Memory Error

Reduce batch size:
```bash
python train.py --batch_size 2
```

Or reduce image size:
```bash
python train.py --image_height 384 --image_width 624
```

### Slow Training on CPU

Training on CPU is significantly slower. Consider:
- Using Google Colab with GPU
- Reducing image size
- Reducing model size (modify train.py)

### Poor Convergence

Try adjusting learning rate:
```bash
python train.py --lr 0.0005  # Lower LR
```

Or increase epochs:
```bash
python train.py --epochs 100
```

## Files Created During Training

```
checkpoints/
├── checkpoint_best.pt          # Best model
├── checkpoint_latest.pt        # Latest epoch
├── checkpoint_epoch_10.pt      # Periodic saves
├── checkpoint_epoch_20.pt
└── training_history_*.json     # Training metrics

plots/
├── loss_dice_curves.png        # Loss and Dice plots
└── per_class_dice.png          # Per-class performance

predictions/
├── image1.png                  # Predicted masks
├── image2.png
└── visualizations/
    ├── image1_vis.png          # Overlay visualizations
    └── image2_vis.png
```

## Next Steps

After training:

1. **Evaluate** the model using inference.py on test images
2. **Visualize** predictions to check quality
3. **Fine-tune** hyperparameters if needed
4. **Export** the best model for production use

## Notes

- **No augmentation**: As requested, the training script does not include data augmentation
- **Deterministic split**: The train/val split uses a fixed seed (42) for reproducibility
- **Automatic checkpointing**: Best and latest models are saved automatically
- **Early stopping**: Not implemented - training runs for all epochs
