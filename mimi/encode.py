import argparse
import math
import os
import pathlib
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import rustymimi

# Constants
FRAME_RATE = 12.5
TARGET_SR = 24000


def load_and_preprocess(path: pathlib.Path, target_sr: int = TARGET_SR) -> Tuple[np.ndarray, float]:
    """
    Loads audio, downmixes to mono if needed, and resamples to target rate.
    Returns the processed audio and its duration in seconds.
    """
    # Load audio. sf.read returns (N, C) for multi-channel, (N,) for mono by default if always_2d=False
    data, sr = sf.read(str(path))
    
    # Downmix to mono if needed
    if data.ndim > 1 and data.shape[1] > 1:
        mono = data.mean(axis=1).astype(np.float32)
    else:
        mono = data.astype(np.float32)
    
    # Resample if necessary
    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        up = target_sr // g
        down = sr // g
        mono = resample_poly(mono, up, down).astype(np.float32)
        
    duration = len(mono) / target_sr
    return mono, duration


def encode_full(
    pcm: np.ndarray,
    model_path: str,
) -> Tuple[np.ndarray, int]:
    """
    Full (non-streamed) encode of entire PCM array.
    Returns (tokens [K, T], pad_samples).
    """
    tokenizer = rustymimi.Tokenizer(model_path)
    pcm_batch = pcm[None, None, :].astype(np.float32)
    codes = tokenizer.encode(pcm_batch)
    
    if codes.dtype != np.uint32:
        codes = codes.astype(np.uint32)
        
    return codes[0], 0


def encode_stream(
    pcm: np.ndarray,
    model_path: str,
    sample_rate: int = TARGET_SR
) -> Tuple[np.ndarray, int]:
    """
    Stream encode using exact Mimi frame steps.
    Returns (tokens [K, T], pad_samples).
    """
    tokenizer = rustymimi.Tokenizer(model_path)
    frame_size = int(round(sample_rate / FRAME_RATE))
    
    n = len(pcm)
    pad = (-n) % frame_size
    if pad:
        pcm = np.pad(pcm, (0, pad), mode="constant")
        
    codes_acc: List[np.ndarray] = []
    
    for start in range(0, len(pcm), frame_size):
        end = start + frame_size
        chunk = pcm[start:end]
        pcm_batch = chunk[None, None, :].astype(np.float32)
        out = tokenizer.encode_step(pcm_batch)
        
        if out is not None:
            codes_acc.append(out)
                
    if not codes_acc:
        raise RuntimeError("Streaming encode produced no tokens")
        
    codes = np.concatenate(codes_acc, axis=2)
    if codes.dtype != np.uint32:
        codes = codes.astype(np.uint32)
        
    return codes[0], pad


def load_transcript(audio_path: pathlib.Path) -> Optional[str]:
    """Load transcript from .txt file if it exists."""
    txt_path = audio_path.with_suffix('.txt')
    if txt_path.exists():
        try:
            return txt_path.read_text(encoding='utf-8').strip()
        except Exception as e:
            print(f"Warning: Could not read transcript {txt_path}: {e}")
            return None
    return None


def save_output(
    tokens: np.ndarray,
    output_path: pathlib.Path,
    metadata: dict
):
    """Saves tokens and metadata to a compressed .npz file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, tokens=tokens, **metadata)


def process_file(
    audio_path: pathlib.Path,
    model_path: str,
    output_path: Optional[pathlib.Path] = None,
    sample_id: Optional[str] = None,
    use_streaming: bool = False
) -> dict:
    """
    Process a single file: load, encode, save.
    Returns metadata dict.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    pcm, duration = load_and_preprocess(audio_path)
    
    if use_streaming:
        tokens, pad_samples = encode_stream(pcm, model_path)
    else:
        tokens, pad_samples = encode_full(pcm, model_path)
    
    num_codebooks = tokens.shape[0]
    final_sample_id = sample_id or audio_path.stem
    rel_path = audio_path.name # Default to name if no relative context
    
    metadata = {
        "duration_sec": float(duration),
        "rvq_levels": int(num_codebooks),
        "frame_hz": FRAME_RATE,
        "sr_proc": TARGET_SR,
        "sample_id": final_sample_id,
        "rel_audio_path": rel_path,
        "pad_samples": pad_samples
    }
    
    # Include transcript if available
    transcript = load_transcript(audio_path)
    if transcript is not None:
        metadata["transcript"] = transcript
    
    if output_path:
        final_out_path = output_path
    else:
        final_out_path = audio_path.parent / (audio_path.stem + "_encoded.npz")
    save_output(tokens, final_out_path, metadata)
    
    return metadata


def process_batch(
    input_dir: pathlib.Path,
    output_dir: Optional[pathlib.Path],
    model_path: str,
    extensions: List[str],
    skip_existing: bool = False,
    max_files: Optional[int] = None,
    use_streaming: bool = False
):
    """Recursively processes all audio files in input_dir."""
    if output_dir is None:
        output_dir = input_dir.parent / (input_dir.name + "_encoded")
        print(f"Output directory not specified. Using default: {output_dir}")
        
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect files
    all_files = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            if any(f.lower().endswith(ext) for ext in extensions):
                all_files.append(pathlib.Path(root) / f)
    all_files.sort()
    
    if max_files is not None:
        all_files = all_files[:max_files]
    
    print(f"Found {len(all_files)} files to process.")
    
    processed = 0
    skipped = 0
    failed = 0
    
    for i, audio_path in enumerate(all_files, 1):
        try:
            rel_path = audio_path.relative_to(input_dir)
            out_file = output_dir / rel_path.with_suffix('.npz')
            
            if skip_existing and out_file.exists():
                skipped += 1
                continue
            
            print(f"[{i}/{len(all_files)}] Encoding {rel_path}")
            
            process_file(
                audio_path,
                model_path,
                output_path=out_file,
                sample_id=rel_path.stem,
                use_streaming=use_streaming
            )
            processed += 1
            
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            failed += 1

    print(f"Total: {len(all_files)} | Processed: {processed} | Skipped: {skipped} | Failed: {failed}")


def main():
    parser = argparse.ArgumentParser(description="Mimi Audio Tokenizer")
    
    # Input arguments
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("audio", type=str, nargs="?", help="Single input audio file")
    group.add_argument("--input-dir", type=str, help="Directory for batch processing")
    
    parser.add_argument("--model", required=True, type=str, help="Path to Mimi model (.safetensors)")
    parser.add_argument("--out", type=str, help="Output path (single file mode) or directory (batch mode)")
    
    # Optional arguments
    parser.add_argument("--extensions", type=str, default=".flac,.wav", help="Comma-separated extensions (batch mode)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip existing output files")
    parser.add_argument("--sample-id", type=str, help="Sample ID (single file mode)")
    parser.add_argument("--max-files", type=int, help="Limit number of files to process (batch mode)")
    parser.add_argument("--streaming", action="store_true", help="Use streaming encoding (slower but lower memory usage)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model):
        parser.error(f"Model file not found: {args.model}")

    if args.audio:
        # Single file mode
        out_path = pathlib.Path(args.out) if args.out else None
        try:
            print(f"Encoding {args.audio}...")
            process_file(
                pathlib.Path(args.audio),
                args.model,
                output_path=out_path,
                sample_id=args.sample_id,
                use_streaming=args.streaming
            )
            print(f"Successfully processed {args.audio}")
        except Exception as e:
            print(f"Error: {e}")
    else:
        # Batch mode
        if not args.out:
            input_path = pathlib.Path(args.input_dir)
            args.out = input_path.parent / (input_path.name + "_encoded")
            print(f"Output directory not specified. Using default: {args.out}")
            
        exts = [e.strip().lower() for e in args.extensions.split(',')]
        process_batch(
            pathlib.Path(args.input_dir),
            pathlib.Path(args.out),
            args.model,
            exts,
            skip_existing=args.skip_existing,
            max_files=args.max_files,
            use_streaming=args.streaming
        )

if __name__ == "__main__":
    main()
