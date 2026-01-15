"""
Visualize training metrics from training history
Plots loss and Dice coefficient curves

Usage:
    python visualize_training.py --history checkpoints/training_history_*.json
"""

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(history_file, output_dir="plots"):
    """Plot training metrics from history file"""
    
    # Load history
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Plot Loss
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    plt.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training and Validation Loss', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    # Plot Dice Score
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_dice'], 'b-', label='Train Dice', linewidth=2)
    plt.plot(epochs, history['val_dice'], 'r-', label='Val Dice', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Dice Score', fontsize=12)
    plt.title('Training and Validation Dice Score', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = output_dir / "loss_dice_curves.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()
    
    # Plot Per-Class Dice Scores
    if 'val_class_dice' in history and len(history['val_class_dice']) > 0:
        val_class_dice = np.array(history['val_class_dice'])
        class_names = ['Background', 'Row 1', 'Row 2', 'Row 3', 'Row 4']
        
        plt.figure(figsize=(14, 6))
        
        for i, class_name in enumerate(class_names):
            plt.plot(epochs, val_class_dice[:, i], 
                    label=class_name, linewidth=2, marker='o', markersize=3)
        
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Dice Score', fontsize=12)
        plt.title('Per-Class Validation Dice Scores', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        output_path = output_dir / "per_class_dice.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()
    
    # Print summary statistics
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"Total epochs: {len(epochs)}")
    print(f"\nFinal Training Loss: {history['train_loss'][-1]:.4f}")
    print(f"Final Validation Loss: {history['val_loss'][-1]:.4f}")
    print(f"\nFinal Training Dice: {history['train_dice'][-1]:.4f}")
    print(f"Final Validation Dice: {history['val_dice'][-1]:.4f}")
    print(f"\nBest Validation Loss: {min(history['val_loss']):.4f} (Epoch {np.argmin(history['val_loss'])+1})")
    print(f"Best Validation Dice: {max(history['val_dice']):.4f} (Epoch {np.argmax(history['val_dice'])+1})")
    
    if 'val_class_dice' in history and len(history['val_class_dice']) > 0:
        final_class_dice = val_class_dice[-1]
        print(f"\nFinal Per-Class Dice Scores:")
        for i, class_name in enumerate(class_names):
            print(f"  {class_name:12s}: {final_class_dice[i]:.4f}")
    
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Visualize training metrics")
    parser.add_argument("--history", type=str, required=True,
                       help="Path to training history JSON file")
    parser.add_argument("--output_dir", type=str, default="plots",
                       help="Directory to save plots")
    args = parser.parse_args()
    
    history_file = Path(args.history)
    if not history_file.exists():
        print(f"Error: History file not found: {history_file}")
        return
    
    print(f"Loading training history from: {history_file}")
    plot_training_history(history_file, args.output_dir)
    print(f"\nPlots saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
