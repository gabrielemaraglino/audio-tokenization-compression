import argparse
import os
import pathlib
import sys
import numpy as np
import soundfile as sf
import rustymimi

def decode_file(
    npz_path: pathlib.Path,
    model_path: str,
    output_path: pathlib.Path
):
    """
    Decode a single .npz file containing Mimi tokens back to audio.
    """
    if not npz_path.exists():
        raise FileNotFoundError(f"Token file not found: {npz_path}")

    print(f"Loading model from {model_path}...")
    tokenizer = rustymimi.Tokenizer(model_path)

    print(f"Loading tokens from {npz_path}...")
    try:
        data = np.load(npz_path)
        tokens = data['tokens']  # Shape: (T, K)
    except Exception as e:
        raise RuntimeError(f"Failed to load .npz file: {e}")

    print(f"Tokens shape: {tokens.shape}")
    # Mimi expects [Batch, K, T]
    # tokens is [K, T], so we just add batch dim -> [1, K, T]
    tokens_input = np.ascontiguousarray(tokens[None, :, :]).astype(np.uint32)
    
    print("Decoding...")
    # decode returns [Batch, Channels, Time]
    pcm = tokenizer.decode(tokens_input)
    
    # Extract first batch item and first channel -> (Time,)
    audio_data = pcm[0, 0]
    
    # Save to file
    sr = 24000  # Mimi default
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio_data, sr)
    print(f"Saved to {output_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Decode Mimi .npz tokens back to audio")
    parser.add_argument("npz_file", type=str, help="Input .npz file containing tokens")
    parser.add_argument("--model", required=True, type=str, help="Path to Mimi model (.safetensors)")
    parser.add_argument("--out", type=str, help="Output .wav file path (default: same name as input)")
    
    args = parser.parse_args()
    
    npz_path = pathlib.Path(args.npz_file)
    if args.out:
        out_path = pathlib.Path(args.out)
    else:
        out_path = npz_path.parent / (npz_path.stem + "_decoded.wav")
        print(f"Output file not specified. Using default: {out_path}")
        
    try:
        decode_file(npz_path, args.model, out_path)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
