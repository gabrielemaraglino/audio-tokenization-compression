import argparse
import pathlib
import sys
import numpy as np
import soundfile as sf
import rustymimi

def decode_chunked(
    npz_path: pathlib.Path,
    model_path: str,
    output_path: pathlib.Path,
    chunk_minutes: int = 5
):
    """
    Decode a large .npz token file by splitting it into chunks.
    """
    if not npz_path.exists():
        raise FileNotFoundError(f"Token file not found: {npz_path}")

    print(f"Loading tokens from {npz_path}...")
    try:
        data = np.load(npz_path)
        tokens = data['tokens']  # Shape: (K, T)
    except Exception as e:
        raise RuntimeError(f"Failed to load .npz file: {e}")

    print(f"Tokens shape: {tokens.shape}")
    
    # Calculate chunk size in tokens
    # Mimi frame rate is 12.5 Hz
    frame_rate = 12.5
    chunk_tokens = int(chunk_minutes * 60 * frame_rate)
    
    total_tokens = tokens.shape[1]
    total_chunks = int(np.ceil(total_tokens / chunk_tokens))
    
    print(f"Splitting into {chunk_minutes}-minute chunks ({chunk_tokens} tokens)...")
    print(f"Loading model from {model_path}...")
    
    all_audio = []
    
    for i in range(total_chunks):
        # Re-initialize tokenizer for each chunk to avoid state accumulation/context limits
        tokenizer = rustymimi.Tokenizer(model_path)
        
        start_idx = i * chunk_tokens
        end_idx = min((i + 1) * chunk_tokens, total_tokens)
        
        # Extract chunk: (K, T_chunk)
        chunk_tokens_data = tokens[:, start_idx:end_idx]
        
        # Prepare for Mimi: (1, K, T_chunk)
        # Ensure contiguous memory
        chunk_input = np.ascontiguousarray(chunk_tokens_data[None, :, :]).astype(np.uint32)
        
        print(f"[{i+1}/{total_chunks}] Decoding chunk {i+1}...")
        
        # Decode: returns (1, 1, T_audio)
        pcm = tokenizer.decode(chunk_input)
        
        # Extract audio: (T_audio,)
        audio_chunk = pcm[0, 0]
        all_audio.append(audio_chunk)
        
    print("Concatenating audio...")
    final_audio = np.concatenate(all_audio)
    
    # Save to file
    sr = 24000  # Mimi default
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), final_audio, sr)
    print(f"Saved to {output_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Decode long Mimi tokens by chunking")
    parser.add_argument("npz_file", type=str, help="Input .npz file containing tokens")
    parser.add_argument("--model", required=True, type=str, help="Path to Mimi model (.safetensors)")
    parser.add_argument("--out", type=str, help="Output .wav file path")
    parser.add_argument("--chunk-minutes", type=int, default=5, help="Length of each chunk in minutes (default: 5)")
    
    args = parser.parse_args()
    
    npz_path = pathlib.Path(args.npz_file)
    if args.out:
        out_path = pathlib.Path(args.out)
    else:
        out_path = npz_path.parent / (npz_path.stem + "_decoded.wav")
        print(f"Output file not specified. Using default: {out_path}")
        
    try:
        decode_chunked(npz_path, args.model, out_path, args.chunk_minutes)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
