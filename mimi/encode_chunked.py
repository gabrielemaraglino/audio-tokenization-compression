import argparse
import pathlib
import numpy as np
import soundfile as sf
from encode import load_and_preprocess, encode_full, encode_stream

def split_and_encode(
    audio_path: str,
    model_path: str,
    output_path: str,
    chunk_minutes: int = 5,
    use_streaming: bool = True
):
    """
    Split a long audio file into chunks and encode each chunk.
    
    Args:
        audio_path: Path to the long audio file
        model_path: Path to the Mimi model checkpoint
        output_path: Where to save the final .npz file
        chunk_minutes: Length of each chunk in minutes
        use_streaming: Whether to use streaming encoder
    """
    print(f"Loading audio from {audio_path}...")
    audio_path = pathlib.Path(audio_path)
    
    # Load and preprocess the full audio
    pcm, duration_sec = load_and_preprocess(audio_path)
    
    print(f"Audio duration: {duration_sec:.2f} seconds ({duration_sec/60:.2f} minutes)")
    print(f"Splitting into {chunk_minutes}-minute chunks...")
    
    # Calculate chunk size in samples
    target_sr = 24000
    chunk_samples = chunk_minutes * 60 * target_sr
    
    all_tokens = []
    total_chunks = int(np.ceil(len(pcm) / chunk_samples))
    
    for i in range(total_chunks):
        start_idx = i * chunk_samples
        end_idx = min((i + 1) * chunk_samples, len(pcm))
        chunk_pcm = pcm[start_idx:end_idx]
        
        print(f"[{i+1}/{total_chunks}] Encoding chunk {i+1} ({len(chunk_pcm)/target_sr:.2f}s)...")
        
        if use_streaming:
            tokens, _ = encode_stream(chunk_pcm, model_path, sample_rate=target_sr)
        else:
            tokens, _ = encode_full(chunk_pcm, model_path, sample_rate=target_sr)
        
        all_tokens.append(tokens)
    
    # Concatenate all token sequences along the time dimension
    print("Concatenating token sequences...")
    final_tokens = np.concatenate(all_tokens, axis=1)  # (K, T)
    
    print(f"Final token shape: {final_tokens.shape}")
    np.savez_compressed(
        output_path,
        tokens=final_tokens,
        duration_sec=duration_sec
    )
    
    print(f"Saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Encode very long audio files by splitting into chunks"
    )
    parser.add_argument("audio", help="Path to the audio file")
    parser.add_argument("--model", required=True, help="Path to Mimi model checkpoint")
    parser.add_argument("--out", required=True, help="Output .npz file path")
    parser.add_argument(
        "--chunk-minutes",
        type=int,
        default=5,
        help="Length of each chunk in minutes (default: 5)"
    )
    # Encoding mode options
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--streaming",
        action="store_true",
        default=True,
        help="Use streaming encoder (default)"
    )
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="Use full encoder (not recommended for long files)"
    )
    
    args = parser.parse_args()
    
    # Logic: Default is streaming (True). If --full is passed, streaming becomes False.
    # If --streaming is passed (or neither), it remains True.
    use_streaming = not args.full
    
    split_and_encode(
        audio_path=args.audio,
        model_path=args.model,
        output_path=args.out,
        chunk_minutes=args.chunk_minutes,
        use_streaming=use_streaming
    )


if __name__ == "__main__":
    main()
