"""
Training script for ECG row segmentation
Trains a U-Net model to segment ECG images into background and 4 ECG rows

Usage:
    python train.py --epochs 50 --batch_size 4 --lr 0.001
"""

import os
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import cv2
from tqdm import tqdm
import json
from datetime import datetime


class ECGSegmentationDataset(Dataset):
    """Dataset for ECG segmentation task"""
    
    def __init__(self, images_dir, masks_dir, image_size=(512, 832)):
        """
        Args:
            images_dir: Directory containing ECG images
            masks_dir: Directory containing segmentation masks
            image_size: Target size (height, width) for resizing
        """
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_size = image_size
        
        # Get all image files
        self.image_files = sorted(list(self.images_dir.glob("*.png")))
        
        # Verify masks exist
        self.valid_samples = []
        for img_file in self.image_files:
            mask_file = self.masks_dir / img_file.name
            if mask_file.exists():
                self.valid_samples.append(img_file.name)
        
        print(f"Found {len(self.valid_samples)} valid image-mask pairs")
    
    def __len__(self):
        return len(self.valid_samples)
    
    def __getitem__(self, idx):
        """
        Returns:
            image: Tensor of shape (1, H, W) - grayscale
            mask: Tensor of shape (H, W) - class indices (0-4)
        """
        img_name = self.valid_samples[idx]
        
        # Load image (grayscale)
        img_path = self.images_dir / img_name
        image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        
        # Load mask
        mask_path = self.masks_dir / img_name
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        
        # Resize
        image = cv2.resize(image, (self.image_size[1], self.image_size[0]), 
                          interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.image_size[1], self.image_size[0]), 
                         interpolation=cv2.INTER_NEAREST)
        
        # Convert mask values to class indices
        # Original: 0=background, 64=row1, 128=row2, 192=row3, 255=row4
        # Target: 0=background, 1=row1, 2=row2, 3=row3, 4=row4
        mask_classes = np.zeros_like(mask, dtype=np.int64)
        mask_classes[mask == 64] = 1
        mask_classes[mask == 128] = 2
        mask_classes[mask == 192] = 3
        mask_classes[mask == 255] = 4
        
        # Normalize image to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Convert to tensors
        image = torch.from_numpy(image).unsqueeze(0)  # Add channel dim
        mask = torch.from_numpy(mask_classes).long()
        
        return image, mask


class DoubleConv(nn.Module):
    """Double convolution block for U-Net"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)


class UNet(nn.Module):
    """U-Net architecture for segmentation"""
    
    def __init__(self, in_channels=1, num_classes=5):
        super().__init__()
        
        # Encoder
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        
        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)
        
        # Decoder
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        
        # Output
        self.out = nn.Conv2d(64, num_classes, kernel_size=1)
    
    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool1(enc1))
        enc3 = self.enc3(self.pool2(enc2))
        enc4 = self.enc4(self.pool3(enc3))
        
        # Bottleneck
        bottleneck = self.bottleneck(self.pool4(enc4))
        
        # Decoder with skip connections
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat([dec4, enc4], dim=1)
        dec4 = self.dec4(dec4)
        
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat([dec3, enc3], dim=1)
        dec3 = self.dec3(dec3)
        
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.dec2(dec2)
        
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.dec1(dec1)
        
        return self.out(dec1)


def dice_coefficient(pred, target, num_classes=5, smooth=1e-6):
    """
    Calculate Dice coefficient for multi-class segmentation
    
    Args:
        pred: Predictions (B, C, H, W)
        target: Ground truth (B, H, W)
        num_classes: Number of classes
        smooth: Smoothing factor
    
    Returns:
        Mean Dice score across all classes
    """
    dice_scores = []
    pred_classes = torch.argmax(pred, dim=1)
    
    for c in range(num_classes):
        pred_c = (pred_classes == c).float()
        target_c = (target == c).float()
        
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        
        dice = (2. * intersection + smooth) / (union + smooth)
        dice_scores.append(dice.item())
    
    return np.mean(dice_scores), dice_scores


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    total_dice = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, masks)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Metrics
        total_loss += loss.item()
        dice, _ = dice_coefficient(outputs, masks)
        total_dice += dice
        
        pbar.set_postfix({'loss': loss.item(), 'dice': dice})
    
    avg_loss = total_loss / len(dataloader)
    avg_dice = total_dice / len(dataloader)
    
    return avg_loss, avg_dice


def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    total_dice = 0
    all_class_dice = np.zeros(5)
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Validation")
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            # Metrics
            total_loss += loss.item()
            dice, class_dice = dice_coefficient(outputs, masks)
            total_dice += dice
            all_class_dice += np.array(class_dice)
            
            pbar.set_postfix({'loss': loss.item(), 'dice': dice})
    
    avg_loss = total_loss / len(dataloader)
    avg_dice = total_dice / len(dataloader)
    avg_class_dice = all_class_dice / len(dataloader)
    
    return avg_loss, avg_dice, avg_class_dice


def main():
    parser = argparse.ArgumentParser(description="Train ECG segmentation model")
    parser.add_argument("--dataset_dir", type=str, 
                       default="dataset",
                       help="Path to dataset directory")
    parser.add_argument("--epochs", type=int, default=50, 
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, 
                       help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, 
                       help="Learning rate")
    parser.add_argument("--image_height", type=int, default=512, 
                       help="Input image height")
    parser.add_argument("--image_width", type=int, default=832, 
                       help="Input image width")
    parser.add_argument("--val_split", type=float, default=0.2, 
                       help="Validation split ratio")
    parser.add_argument("--output_dir", type=str, default="checkpoints", 
                       help="Directory to save model checkpoints")
    parser.add_argument("--resume", type=str, default=None, 
                       help="Path to checkpoint to resume from")
    args = parser.parse_args()
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Dataset
    dataset_dir = Path(args.dataset_dir)
    images_dir = dataset_dir / "images"
    masks_dir = dataset_dir / "masks"
    
    print("Loading dataset...")
    full_dataset = ECGSegmentationDataset(
        images_dir=images_dir,
        masks_dir=masks_dir,
        image_size=(args.image_height, args.image_width)
    )
    
    # Train/Val split
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    # Model
    print("Initializing model...")
    model = UNet(in_channels=1, num_classes=5).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Resume from checkpoint
    start_epoch = 0
    best_val_dice = 0.0
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_dice = checkpoint.get('best_val_dice', 0.0)
    
    # Training history
    history = {
        'train_loss': [],
        'train_dice': [],
        'val_loss': [],
        'val_dice': [],
        'val_class_dice': []
    }
    
    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 50)
        
        # Train
        train_loss, train_dice = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Validate
        val_loss, val_dice, val_class_dice = validate(
            model, val_loader, criterion, device
        )
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_dice'].append(train_dice)
        history['val_loss'].append(val_loss)
        history['val_dice'].append(val_dice)
        history['val_class_dice'].append(val_class_dice.tolist())
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}")
        print(f"  Class Dice: BG={val_class_dice[0]:.4f}, "
              f"R1={val_class_dice[1]:.4f}, R2={val_class_dice[2]:.4f}, "
              f"R3={val_class_dice[3]:.4f}, R4={val_class_dice[4]:.4f}")
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_dice': val_dice,
            'best_val_dice': best_val_dice,
            'args': vars(args)
        }
        
        # Save latest checkpoint
        torch.save(checkpoint, output_dir / "checkpoint_latest.pt")
        
        # Save best checkpoint
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            checkpoint['best_val_dice'] = best_val_dice
            torch.save(checkpoint, output_dir / "checkpoint_best.pt")
            print(f"  ✓ New best model saved! (Dice: {best_val_dice:.4f})")
        
        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save(checkpoint, output_dir / f"checkpoint_epoch_{epoch+1}.pt")
    
    # Save training history
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    history_file = output_dir / f"training_history_{timestamp}.json"
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n{'='*50}")
    print("Training completed!")
    print(f"Best validation Dice: {best_val_dice:.4f}")
    print(f"Checkpoints saved in: {output_dir}")
    print(f"Training history saved to: {history_file}")


if __name__ == "__main__":
    main()
