"""
Batch processing script for generating training dataset
Processes samples efficiently for segmentation model training
"""

import argparse
from pathlib import Path
import pandas as pd
from main import SegmentationPipeline


def generate_sample_list_from_csv(csv_path, output_file, sample_limit=None):
    """
    Generate sample list from results.csv
    
    Args:
        csv_path: Path to results.csv with train_id and source columns
        output_file: Output sample list file
        sample_limit: Limit number of samples (None for all)
    """
    df = pd.read_csv(csv_path)
    
    # Filter samples with low SNR if needed
    # df = df[df['snr_score'] < 23.0]  # Uncomment to filter low SNR samples
    
    sample_pairs = []
    for _, row in df.iterrows():
        sample_id = str(row['train_id'])
        source = row['source']
        sample_pairs.append(f"{sample_id},{source}")
        
        if sample_limit and len(sample_pairs) >= sample_limit:
            break
    
    # Write to file
    with open(output_file, 'w') as f:
        f.write("# Sample list generated from results.csv\n")
        f.write("# Format: sample_id,source\n")
        for pair in sample_pairs:
            f.write(f"{pair}\n")
    
    print(f"Generated sample list: {output_file}")
    print(f"Total samples: {len(sample_pairs)}")
    return output_file


def main():
    parser = argparse.ArgumentParser(description='Batch process ECG samples for training dataset')
    parser.add_argument('--results_csv', type=str, 
                        default='../train_data_all_predictions_state/results.csv',
                        help='Path to results.csv with sample information')
    parser.add_argument('--data_dir', type=str, default='../data/train',
                        help='Root directory containing training data')
    parser.add_argument('--output_dir', type=str, default='./training_output',
                        help='Directory to save rectified images')
    parser.add_argument('--mask_dir', type=str, default='./training_masks',
                        help='Directory to save segmentation masks')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of samples to process')
    parser.add_argument('--low_snr_only', action='store_true',
                        help='Process only low SNR samples (< 23)')
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug mode')
    
    args = parser.parse_args()
    
    script_dir = Path(__file__).parent
    results_csv = Path(args.results_csv)
    if not results_csv.is_absolute():
        results_csv = script_dir / results_csv
    
    # Generate sample list
    sample_list_file = script_dir / 'batch_sample_list.txt'
    
    if results_csv.exists():
        print(f"Reading samples from: {results_csv}")
        generate_sample_list_from_csv(results_csv, sample_list_file, args.limit)
    else:
        print(f"Warning: Results CSV not found: {results_csv}")
        print("Processing all samples in data directory instead...")
        sample_list_file = None
    
    # Create pipeline
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = script_dir / data_dir
    
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = script_dir / output_dir
    
    mask_dir = Path(args.mask_dir)
    if not mask_dir.is_absolute():
        mask_dir = script_dir / mask_dir
    
    pipeline = SegmentationPipeline(
        data_dir=data_dir,
        output_dir=output_dir,
        mask_dir=mask_dir,
        debug=args.debug
    )
    
    # Process samples
    if sample_list_file and sample_list_file.exists():
        print(f"\nProcessing samples from list: {sample_list_file}")
        results = pipeline.process_sample_list(sample_list_file)
    else:
        print(f"\nProcessing all samples from: {data_dir}")
        results = pipeline.process_all_in_directory(limit=args.limit)
    
    # Print summary
    pipeline.print_summary(results)
    
    print("\n" + "="*80)
    print("BATCH PROCESSING COMPLETE")
    print("="*80)
    print(f"\nRectified images: {output_dir}")
    print(f"Segmentation masks: {mask_dir}")
    print(f"\nYou can now use these for training a segmentation model.")


if __name__ == '__main__':
    main()
