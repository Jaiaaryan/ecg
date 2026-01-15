"""
Utility functions for ECG segmentation task
"""

import os
import cv2
import numpy as np
from pathlib import Path


def load_image(image_path, color_mode='RGB'):
    """
    Load an image from file
    
    Args:
        image_path: Path to image file
        color_mode: 'RGB', 'BGR', or 'GRAY'
    
    Returns:
        numpy.ndarray: Loaded image
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    if color_mode == 'GRAY':
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    else:
        image = cv2.imread(str(image_path))
        if color_mode == 'RGB' and image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    return image


def save_image(image, save_path, color_mode='RGB'):
    """
    Save an image to file
    
    Args:
        image: Image array
        save_path: Path to save image
        color_mode: 'RGB', 'BGR', or 'GRAY'
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    if color_mode == 'RGB' and image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    success = cv2.imwrite(str(save_path), image)
    if not success:
        raise IOError(f"Failed to save image: {save_path}")


def visualize_mask_overlay(image, mask, alpha=0.5, mask_color=(0, 255, 0)):
    """
    Create an overlay visualization of image and mask
    
    Args:
        image: Original image (H x W x 3)
        mask: Binary mask (H x W)
        alpha: Overlay transparency
        mask_color: RGB color for mask overlay
    
    Returns:
        numpy.ndarray: Overlay image
    """
    if image.shape[:2] != mask.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
    
    overlay = image.copy()
    
    # Create colored mask
    colored_mask = np.zeros_like(image)
    colored_mask[mask > 0] = mask_color
    
    # Blend
    overlay = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)
    
    return overlay


def calculate_mask_coverage(mask):
    """
    Calculate the percentage of mask coverage
    
    Args:
        mask: Binary mask
    
    Returns:
        float: Coverage percentage
    """
    total_pixels = mask.size
    white_pixels = np.sum(mask > 0)
    coverage = (white_pixels / total_pixels) * 100
    return coverage


def get_sample_info(data_dir, sample_id):
    """
    Get information about a sample
    
    Args:
        data_dir: Root data directory
        sample_id: Sample ID
    
    Returns:
        dict: Sample information
    """
    sample_dir = Path(data_dir) / sample_id
    
    info = {
        'sample_id': sample_id,
        'sample_dir': str(sample_dir),
        'exists': sample_dir.exists(),
        'images': [],
        'csv_path': None
    }
    
    if sample_dir.exists():
        # Find PNG files
        png_files = list(sample_dir.glob("*.png"))
        info['images'] = [f.name for f in png_files]
        
        # Find CSV file
        csv_file = sample_dir / f"{sample_id}.csv"
        if csv_file.exists():
            info['csv_path'] = str(csv_file)
    
    return info


def create_comparison_grid(images, titles=None, rows=1, cols=None):
    """
    Create a grid of images for comparison
    
    Args:
        images: List of images
        titles: List of titles for each image
        rows: Number of rows
        cols: Number of columns (auto-calculated if None)
    
    Returns:
        numpy.ndarray: Grid image
    """
    n_images = len(images)
    
    if cols is None:
        cols = (n_images + rows - 1) // rows
    
    # Get max dimensions
    max_h = max(img.shape[0] for img in images)
    max_w = max(img.shape[1] for img in images)
    
    # Create grid
    grid_h = max_h * rows
    grid_w = max_w * cols
    
    # Determine if grayscale or color
    if images[0].ndim == 3:
        grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
    else:
        grid = np.zeros((grid_h, grid_w), dtype=np.uint8)
    
    for idx, img in enumerate(images):
        row = idx // cols
        col = idx % cols
        
        # Resize if needed
        if img.shape[0] != max_h or img.shape[1] != max_w:
            img = cv2.resize(img, (max_w, max_h))
        
        # Place in grid
        y1 = row * max_h
        y2 = y1 + max_h
        x1 = col * max_w
        x2 = x1 + max_w
        
        grid[y1:y2, x1:x2] = img
        
        # Add title if provided
        if titles and idx < len(titles):
            cv2.putText(
                grid, titles[idx],
                (x1 + 10, y1 + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (255, 255, 255), 2, cv2.LINE_AA
            )
    
    return grid


def verify_model_weights(stage0_weight, stage1_weight):
    """
    Verify that model weight files exist
    
    Args:
        stage0_weight: Path to stage0 weights
        stage1_weight: Path to stage1 weights
    
    Returns:
        tuple: (bool, str) - (success, error_message)
    """
    stage0_path = Path(stage0_weight)
    stage1_path = Path(stage1_weight)
    
    if not stage0_path.exists():
        return False, f"Stage 0 weights not found: {stage0_path}"
    
    if not stage1_path.exists():
        return False, f"Stage 1 weights not found: {stage1_path}"
    
    return True, "All model weights found"


def create_debug_visualization(original, rectified, mask, save_path):
    """
    Create a debug visualization with original, rectified, and mask
    
    Args:
        original: Original image
        rectified: Rectified image
        mask: Segmentation mask
        save_path: Path to save visualization
    """
    # Resize images to same height
    target_h = 600
    
    def resize_keep_aspect(img, target_height):
        h, w = img.shape[:2]
        scale = target_height / h
        new_w = int(w * scale)
        return cv2.resize(img, (new_w, target_height))
    
    original_resized = resize_keep_aspect(original, target_h)
    rectified_resized = resize_keep_aspect(rectified, target_h)
    
    # Convert mask to 3-channel
    if mask.ndim == 2:
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    else:
        mask_3ch = mask
    mask_resized = resize_keep_aspect(mask_3ch, target_h)
    
    # Overlay
    overlay = visualize_mask_overlay(rectified_resized, 
                                     cv2.cvtColor(mask_resized, cv2.COLOR_RGB2GRAY) if mask_resized.ndim == 3 else mask_resized)
    
    # Concatenate horizontally
    result = np.hstack([original_resized, rectified_resized, mask_resized, overlay])
    
    # Add labels
    labels = ['Original', 'Rectified', 'Mask', 'Overlay']
    x_positions = [0, original_resized.shape[1], 
                   original_resized.shape[1] + rectified_resized.shape[1],
                   original_resized.shape[1] + rectified_resized.shape[1] + mask_resized.shape[1]]
    
    for label, x_pos in zip(labels, x_positions):
        cv2.putText(result, label, (x_pos + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
    
    save_image(result, save_path)
    print(f"Debug visualization saved: {save_path}")
