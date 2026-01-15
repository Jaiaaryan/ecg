"""
Main Orchestrator for ECG Segmentation Task Pipeline
Processes ECG images through rectification and creates segmentation masks

Usage:
    # Process a single sample
    python main.py --sample_id 1006427285 --source 0001
    
    # Process all samples from a list
    python main.py --sample_list samples.txt
    
    # Process with debug mode
    python main.py --sample_id 1006427285 --source 0001 --debug
"""

import os
import sys
import argparse
import subprocess
import glob
from pathlib import Path
import pandas as pd


class SegmentationPipeline:
    """Orchestrator for ECG segmentation preprocessing pipeline"""
    
    def __init__(self, data_dir, output_dir, mask_dir, 
                 stage0_weight=None, stage1_weight=None, debug=False):
        """
        Initialize pipeline
        
        Args:
            data_dir: Root directory containing train data
            output_dir: Directory to save rectified images
            mask_dir: Directory to save segmentation masks
            stage0_weight: Path to stage0 model weights
            stage1_weight: Path to stage1 model weights
            debug: Enable debug mode
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.mask_dir = Path(mask_dir)
        self.debug = debug
        
        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.mask_dir.mkdir(parents=True, exist_ok=True)
        
        # Script paths
        self.script_dir = Path(__file__).parent
        self.rectification_script = self.script_dir / "rectification.py"
        self.mask_script = self.script_dir / "create_masks.py"
        
        # Model weights
        if stage0_weight is None:
            self.stage0_weight = self.script_dir.parent / "hengck23-submit-physionet" / "weight" / "stage0-640x512-net-iter_0004200.pt"
        else:
            self.stage0_weight = Path(stage0_weight)
            
        if stage1_weight is None:
            self.stage1_weight = self.script_dir.parent / "physio-seg-public-pytorch-net3_009_4200-v1" / "iter_0004200.pt"
        else:
            self.stage1_weight = Path(stage1_weight)
        
        # Verify scripts exist
        if not self.rectification_script.exists():
            raise FileNotFoundError(f"Rectification script not found: {self.rectification_script}")
        if not self.mask_script.exists():
            raise FileNotFoundError(f"Mask creation script not found: {self.mask_script}")
    
    def process_sample(self, sample_id, source):
        """
        Process a single ECG sample through the pipeline
        
        Args:
            sample_id: Sample ID (e.g., '1006427285')
            source: Source ID (e.g., '0001')
        
        Returns:
            dict: Processing status and paths
        """
        result = {
            'sample_id': sample_id,
            'source': source,
            'status': 'pending',
            'rectified_path': None,
            'mask_path': None,
            'error': None
        }
        
        # Construct paths
        sample_dir = self.data_dir / sample_id
        image_name = f"{sample_id}-{source}.png"
        image_path = sample_dir / image_name
        csv_path = sample_dir / f"{sample_id}.csv"
        
        # Output paths
        rectified_path = self.output_dir / image_name
        mask_path = self.mask_dir / image_name
        
        # Check if input files exist
        if not image_path.exists():
            result['status'] = 'error'
            result['error'] = f"Image not found: {image_path}"
            print(f"ERROR: {result['error']}")
            return result
        
        if not csv_path.exists():
            result['status'] = 'error'
            result['error'] = f"CSV not found: {csv_path}"
            print(f"ERROR: {result['error']}")
            return result
        
        print(f"\n{'='*80}")
        print(f"Processing: {sample_id}-{source}")
        print(f"{'='*80}")
        
        # Step 1: Rectification
        print("\n[1/2] Running rectification...")
        try:
            cmd = [
                sys.executable,
                str(self.rectification_script),
                "--image_path", str(image_path),
                "--save_path", str(rectified_path),
                "--stage0_weight", str(self.stage0_weight),
                "--stage1_weight", str(self.stage1_weight)
            ]
            
            if self.debug:
                cmd.append("--debug")
            
            subprocess.run(cmd, check=True, capture_output=False)
            result['rectified_path'] = str(rectified_path)
            print(f"✓ Rectification completed: {rectified_path}")
            
        except subprocess.CalledProcessError as e:
            result['status'] = 'error'
            result['error'] = f"Rectification failed: {e}"
            print(f"✗ ERROR: {result['error']}")
            return result
        
        # Step 2: Create segmentation mask
        print("\n[2/2] Creating segmentation mask...")
        try:
            cmd = [
                sys.executable,
                str(self.mask_script),
                "--csv_path", str(csv_path),
                "--save_path", str(mask_path),
                "--reference_image", str(rectified_path),
                "--simple"
            ]
            
            subprocess.run(cmd, check=True, capture_output=False)
            result['mask_path'] = str(mask_path)
            print(f"✓ Mask creation completed: {mask_path}")
            
        except subprocess.CalledProcessError as e:
            result['status'] = 'error'
            result['error'] = f"Mask creation failed: {e}"
            print(f"✗ ERROR: {result['error']}")
            return result
        
        result['status'] = 'success'
        print(f"\n✓ Sample {sample_id}-{source} processed successfully!")
        return result
    
    def process_sample_list(self, sample_list_file):
        """
        Process multiple samples from a text file
        
        Args:
            sample_list_file: Path to file with sample IDs (format: sample_id,source per line)
        
        Returns:
            list: List of processing results
        """
        results = []
        
        with open(sample_list_file, 'r') as f:
            lines = f.readlines()
        
        print(f"Processing {len(lines)} samples from {sample_list_file}")
        
        for idx, line in enumerate(lines, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            parts = line.split(',')
            if len(parts) != 2:
                print(f"Warning: Invalid line format: {line}")
                continue
            
            sample_id, source = parts[0].strip(), parts[1].strip()
            print(f"\n[{idx}/{len(lines)}] Processing {sample_id}-{source}")
            
            result = self.process_sample(sample_id, source)
            results.append(result)
        
        return results
    
    def process_all_in_directory(self, limit=None):
        """
        Process all samples in the data directory
        
        Args:
            limit: Maximum number of samples to process (None for all)
        
        Returns:
            list: List of processing results
        """
        results = []
        
        # Find all sample directories
        sample_dirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        
        if limit:
            sample_dirs = sample_dirs[:limit]
        
        print(f"Found {len(sample_dirs)} sample directories")
        
        for sample_dir in sample_dirs:
            sample_id = sample_dir.name
            
            # Find all PNG files for this sample
            png_files = list(sample_dir.glob("*.png"))
            
            for png_file in png_files:
                # Extract source from filename (e.g., '1006427285-0001.png' -> '0001')
                filename = png_file.stem
                if '-' in filename:
                    source = filename.split('-')[-1]
                else:
                    continue
                
                result = self.process_sample(sample_id, source)
                results.append(result)
        
        return results
    
    def print_summary(self, results):
        """Print processing summary"""
        success_count = sum(1 for r in results if r['status'] == 'success')
        error_count = sum(1 for r in results if r['status'] == 'error')
        
        print(f"\n{'='*80}")
        print("PROCESSING SUMMARY")
        print(f"{'='*80}")
        print(f"Total samples: {len(results)}")
        print(f"Successful: {success_count}")
        print(f"Failed: {error_count}")
        
        if error_count > 0:
            print(f"\nFailed samples:")
            for r in results:
                if r['status'] == 'error':
                    print(f"  - {r['sample_id']}-{r['source']}: {r['error']}")
        
        # Save results to CSV
        results_csv = self.output_dir / "processing_results.csv"
        df = pd.DataFrame(results)
        df.to_csv(results_csv, index=False)
        print(f"\nResults saved to: {results_csv}")


def main():
    parser = argparse.ArgumentParser(
        description='ECG Segmentation Task Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single sample
  python main.py --sample_id 1006427285 --source 0001

  # Process multiple samples from a list file
  python main.py --sample_list samples.txt

  # Process first 10 samples with debug mode
  python main.py --process_all --limit 10 --debug

  # Custom data directory and output paths
  python main.py --sample_id 1006427285 --source 0001 \\
      --data_dir ../data/train \\
      --output_dir ./output \\
      --mask_dir ./masks
        """
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--sample_id', type=str, help='Single sample ID to process')
    input_group.add_argument('--sample_list', type=str, help='File with list of samples (format: sample_id,source)')
    input_group.add_argument('--process_all', action='store_true', help='Process all samples in data directory')
    
    parser.add_argument('--source', type=str, help='Source ID (required with --sample_id)')
    
    # Directory options
    parser.add_argument('--data_dir', type=str, default='../data/train',
                        help='Root directory containing training data')
    parser.add_argument('--output_dir', type=str, default='./output',
                        help='Directory to save rectified images')
    parser.add_argument('--mask_dir', type=str, default='./masks',
                        help='Directory to save segmentation masks')
    
    # Model weights
    parser.add_argument('--stage0_weight', type=str, default=None,
                        help='Path to stage0 model weights')
    parser.add_argument('--stage1_weight', type=str, default=None,
                        help='Path to stage1 model weights')
    
    # Options
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of samples to process (with --process_all)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.sample_id and not args.source:
        parser.error("--source is required when using --sample_id")
    
    # Resolve paths
    script_dir = Path(__file__).parent
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = script_dir / data_dir
    
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = script_dir / output_dir
    
    mask_dir = Path(args.mask_dir)
    if not mask_dir.is_absolute():
        mask_dir = script_dir / mask_dir
    
    # Create pipeline
    pipeline = SegmentationPipeline(
        data_dir=data_dir,
        output_dir=output_dir,
        mask_dir=mask_dir,
        stage0_weight=args.stage0_weight,
        stage1_weight=args.stage1_weight,
        debug=args.debug
    )
    
    # Process samples
    results = []
    
    if args.sample_id:
        result = pipeline.process_sample(args.sample_id, args.source)
        results = [result]
    
    elif args.sample_list:
        sample_list_path = Path(args.sample_list)
        if not sample_list_path.is_absolute():
            sample_list_path = script_dir / sample_list_path
        results = pipeline.process_sample_list(sample_list_path)
    
    elif args.process_all:
        results = pipeline.process_all_in_directory(limit=args.limit)
    
    # Print summary
    if results:
        pipeline.print_summary(results)


if __name__ == '__main__':
    main()
