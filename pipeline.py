import argparse
import pathlib
import sys
from mimi.encode import process_batch
from analysis.metrics import analyze_directory

def main():
    parser = argparse.ArgumentParser(description="Run Audio Tokenization and Compression Analysis Pipeline")
    
    # Input/Output
    parser.add_argument("--input-dir", required=True, type=str, help="Input directory containing audio files")
    parser.add_argument("--out-dir", type=str, help="Output directory for .npz files (default: input_dir + '_encoded')")
    parser.add_argument("--model", required=True, type=str, help="Path to Mimi model (.safetensors)")
    
    # Tokenization Options
    parser.add_argument("--extensions", type=str, default=".flac,.wav", help="Comma-separated audio extensions")
    parser.add_argument("--skip-existing", action="store_true", help="Skip existing output files")
    parser.add_argument("--max-files", type=int, help="Limit number of files to process")
    parser.add_argument("--streaming", action="store_true", help="Use streaming encoding")
    
    # Analysis Options
    parser.add_argument("--max-audios", type=int, help="Limit analysis to top-N longest samples")
    parser.add_argument("--print-corr", action="store_true", help="Print correlation matrices")
    
    args = parser.parse_args()
    
    # 1. Tokenization
    print("\n" + "="*50)
    print("STEP 1: Tokenization")
    print("="*50 + "\n")
    
    exts = [e.strip().lower() for e in args.extensions.split(',')]
    input_dir = pathlib.Path(args.input_dir)
    
    if args.out_dir:
        output_dir = pathlib.Path(args.out_dir)
    else:
        output_dir = input_dir.parent / (input_dir.name + "_encoded")
    
    try:
        process_batch(
            input_dir=input_dir,
            output_dir=output_dir, 
            model_path=args.model,
            extensions=exts,
            skip_existing=args.skip_existing,
            max_files=args.max_files,
            use_streaming=args.streaming
        )
    except Exception as e:
        print(f"Tokenization failed: {e}", file=sys.stderr)
        sys.exit(1)
        
    # 2. Analysis
    print("\n" + "="*50)
    print("STEP 2: Compression Analysis")
    print("="*50 + "\n")
    
    try:
        analyze_directory(
            path=str(output_dir),
            max_audios=args.max_audios,
            print_corr=args.print_corr
        )
    except Exception as e:
        print(f"Analysis failed: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
