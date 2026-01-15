"""
Inference script for ECG row segmentation
Uses trained model to predict segmentation masks for new ECG images

Usage:
    # Single image
    python inference.py --checkpoint checkpoints/checkpoint_best.pt --image path/to/image.png
    
    # Batch inference
    python inference.py --checkpoint checkpoints/checkpoint_best.pt --input_dir test_images/ --output_dir predictions/
"""

import os
import argparse
from pathlib import Path
import numpy as np
import torch
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt

# Import model from train.py
from train import UNet


def load_model(checkpoint_path, device):
    """Load trained model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Initialize model
    model = UNet(in_channels=1, num_classes=5).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']+1}")
    print(f"Validation Dice: {checkpoint['val_dice']:.4f}")
    
    return model, checkpoint.get('args', {})


def preprocess_image(image_path, target_size=(512, 832)):
    """Load and preprocess image for inference"""
    # Load grayscale image
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    original_size = image.shape[:2]
    
    # Resize
    image_resized = cv2.resize(image, (target_size[1], target_size[0]), 
                               interpolation=cv2.INTER_LINEAR)
    
    # Normalize
    image_norm = image_resized.astype(np.float32) / 255.0
    
    # Convert to tensor
    image_tensor = torch.from_numpy(image_norm).unsqueeze(0).unsqueeze(0)
    
    return image_tensor, original_size


def postprocess_mask(pred_mask, original_size):
    """Convert prediction to mask and resize to original size"""
    # pred_mask shape: (H, W) with class indices
    # Resize to original size
    mask_resized = cv2.resize(pred_mask, (original_size[1], original_size[0]), 
                             interpolation=cv2.INTER_NEAREST)
    
    # Convert class indices back to pixel values
    # 0=background->0, 1=row1->64, 2=row2->128, 3=row3->192, 4=row4->255
    output_mask = np.zeros_like(mask_resized, dtype=np.uint8)
    output_mask[mask_resized == 1] = 64
    output_mask[mask_resized == 2] = 128
    output_mask[mask_resized == 3] = 192
    output_mask[mask_resized == 4] = 255
    
    return output_mask


def predict_single(model, image_path, device, target_size=(512, 832)):
    """Predict segmentation mask for a single image"""
    # Preprocess
    image_tensor, original_size = preprocess_image(image_path, target_size)
    image_tensor = image_tensor.to(device)
    
    # Predict
    with torch.no_grad():
        output = model(image_tensor)
        pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
    
    # Postprocess
    output_mask = postprocess_mask(pred, original_size)
    
    return output_mask, pred


def visualize_prediction(image_path, pred_mask, save_path=None):
    """Visualize prediction alongside original image"""
    # Load original image
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    
    # Create color-coded mask
    colored_mask = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)
    colored_mask[pred_mask == 0] = [0, 0, 0]      # Background: black
    colored_mask[pred_mask == 64] = [255, 0, 0]   # Row 1: red
    colored_mask[pred_mask == 128] = [0, 255, 0]  # Row 2: green
    colored_mask[pred_mask == 192] = [0, 0, 255]  # Row 3: blue
    colored_mask[pred_mask == 255] = [255, 255, 0] # Row 4: yellow
    
    # Create overlay
    image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    overlay = cv2.addWeighted(image_rgb, 0.7, colored_mask, 0.3, 0)
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    axes[1].imshow(colored_mask)
    axes[1].set_title('Predicted Mask')
    axes[1].axis('off')
    
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="ECG segmentation inference")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--image", type=str, default=None,
                       help="Path to single image for inference")
    parser.add_argument("--input_dir", type=str, default=None,
                       help="Directory containing images for batch inference")
    parser.add_argument("--output_dir", type=str, default="predictions",
                       help="Directory to save predictions")
    parser.add_argument("--visualize", action="store_true",
                       help="Create visualization of predictions")
    parser.add_argument("--image_height", type=int, default=512,
                       help="Model input height")
    parser.add_argument("--image_width", type=int, default=832,
                       help="Model input width")
    args = parser.parse_args()
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from: {args.checkpoint}")
    model, train_args = load_model(args.checkpoint, device)
    
    # Use training image size if available
    if train_args:
        target_size = (train_args.get('image_height', args.image_height),
                      train_args.get('image_width', args.image_width))
    else:
        target_size = (args.image_height, args.image_width)
    
    print(f"Model input size: {target_size}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.visualize:
        vis_dir = output_dir / "visualizations"
        vis_dir.mkdir(exist_ok=True)
    
    # Single image inference
    if args.image:
        print(f"\nProcessing single image: {args.image}")
        image_path = Path(args.image)
        
        # Predict
        pred_mask, _ = predict_single(model, image_path, device, target_size)
        
        # Save mask
        output_path = output_dir / image_path.name
        cv2.imwrite(str(output_path), pred_mask)
        print(f"Mask saved to: {output_path}")
        
        # Visualize
        if args.visualize:
            vis_path = vis_dir / f"{image_path.stem}_vis.png"
            visualize_prediction(image_path, pred_mask, vis_path)
    
    # Batch inference
    elif args.input_dir:
        input_dir = Path(args.input_dir)
        image_files = sorted(list(input_dir.glob("*.png")))
        
        print(f"\nProcessing {len(image_files)} images from: {input_dir}")
        
        for image_path in tqdm(image_files, desc="Inference"):
            # Predict
            pred_mask, _ = predict_single(model, image_path, device, target_size)
            
            # Save mask
            output_path = output_dir / image_path.name
            cv2.imwrite(str(output_path), pred_mask)
            
            # Visualize
            if args.visualize:
                vis_path = vis_dir / f"{image_path.stem}_vis.png"
                visualize_prediction(image_path, pred_mask, vis_path)
        
        print(f"\nPredictions saved to: {output_dir}")
        if args.visualize:
            print(f"Visualizations saved to: {vis_dir}")
    
    else:
        print("Error: Please specify either --image or --input_dir")
        return


if __name__ == "__main__":
    main()
