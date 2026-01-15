"""
Check if resizing preserves mask information
Visualizes original vs resized images and masks
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def check_resize(image_path, mask_path, target_sizes):
    """Check multiple resize options"""
    
    # Load original
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    
    print(f"Original size: {img.shape}")
    print(f"Mask values: {np.unique(mask)}")
    
    # Calculate mask statistics
    for val in [64, 128, 192, 255]:
        count = np.sum(mask == val)
        print(f"  Pixels with value {val}: {count}")
    
    fig, axes = plt.subplots(len(target_sizes) + 1, 3, figsize=(15, 5*(len(target_sizes)+1)))
    
    # Original
    axes[0, 0].imshow(img, cmap='gray')
    axes[0, 0].set_title(f'Original Image\n{img.shape}')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(mask, cmap='viridis')
    axes[0, 1].set_title(f'Original Mask\n{mask.shape}')
    axes[0, 1].axis('off')
    
    # Zoom on a region
    h, w = img.shape
    crop = mask[h//3:h//3+200, w//3:w//3+200]
    axes[0, 2].imshow(crop, cmap='viridis')
    axes[0, 2].set_title('Original Mask Crop')
    axes[0, 2].axis('off')
    
    # Test different sizes
    for idx, (h_target, w_target) in enumerate(target_sizes, 1):
        # Resize
        img_resized = cv2.resize(img, (w_target, h_target), interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask, (w_target, h_target), interpolation=cv2.INTER_NEAREST)
        
        # Check if mask values are preserved
        unique_vals = np.unique(mask_resized)
        print(f"\nSize {h_target}x{w_target}:")
        print(f"  Unique mask values: {unique_vals}")
        for val in [64, 128, 192, 255]:
            count = np.sum(mask_resized == val)
            if count > 0:
                print(f"  Pixels with value {val}: {count}")
        
        reduction = img.shape[0] / h_target
        
        axes[idx, 0].imshow(img_resized, cmap='gray')
        axes[idx, 0].set_title(f'Resized Image\n{img_resized.shape}\n({reduction:.2f}x reduction)')
        axes[idx, 0].axis('off')
        
        axes[idx, 1].imshow(mask_resized, cmap='viridis')
        axes[idx, 1].set_title(f'Resized Mask\n{mask_resized.shape}')
        axes[idx, 1].axis('off')
        
        # Crop same relative region
        crop_h = int(200 * h_target / h)
        crop_w = int(200 * w_target / w)
        crop_resized = mask_resized[h_target//3:h_target//3+crop_h, 
                                     w_target//3:w_target//3+crop_w]
        axes[idx, 2].imshow(crop_resized, cmap='viridis')
        axes[idx, 2].set_title('Resized Mask Crop')
        axes[idx, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('resize_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: resize_comparison.png")
    plt.show()


if __name__ == "__main__":
    # Use first sample from dataset
    dataset_dir = Path("dataset")
    images_dir = dataset_dir / "images"
    masks_dir = dataset_dir / "masks"
    
    # Get first image
    image_files = sorted(list(images_dir.glob("*.png")))
    if not image_files:
        print("No images found in dataset/images/")
        exit(1)
    
    image_path = image_files[0]
    mask_path = masks_dir / image_path.name
    
    print(f"Analyzing: {image_path.name}\n")
    
    # Test different resolutions
    target_sizes = [
        (512, 832),    # Current (5.25x reduction)
        (672, 1088),   # 4x reduction
        (896, 1450),   # 3x reduction
        (1344, 2176),  # 2x reduction
    ]
    
    check_resize(image_path, mask_path, target_sizes)
