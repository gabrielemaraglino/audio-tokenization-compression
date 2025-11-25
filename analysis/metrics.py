import argparse
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import tiktoken
from zip2zip_compression import LZWCompressor


# Initialize OpenAI tokenizer for text compression
OPENAI_TOKENIZER = tiktoken.get_encoding("cl100k_base")


# Compression Core 

def make_compressor() -> LZWCompressor:
    """Create LZW compressor with original settings."""
    return LZWCompressor(
        initial_vocab_size=100000,
        max_codebook_size=100000,
        max_subtokens=100,
        pad_token_id=0,
        disabled_ids=[],
    )


def compression_ratio(ids: List[int], compressor: LZWCompressor) -> float:
    """Compute compression ratio for a sequence of token IDs."""
    if len(ids) == 0:
        return float('inf')
    compressed_ids, _, _ = compressor.encode(ids)
    return len(ids) / len(compressed_ids) if len(compressed_ids) > 0 else float('inf')


# Data Class

@dataclass
class SampleResult:
    file_path: str
    channel_ratios: List[float]
    rvq_channels: int
    total_tokens: int
    length_s: Optional[float]
    text_ratio: Optional[float]


# Processing Functions

def summarize_file_lengths(npz_path: str) -> Optional[Dict[str, Any]]:
    """
    Extract duration from .npz file for sorting.
    Returns dict with file_path and length_s, or None if file can't be loaded.
    """
    try:
        data = np.load(npz_path, allow_pickle=True)
    except Exception as e:
        print(f"Failed to load {npz_path}: {e}", file=sys.stderr)
        return None
    
    if 'tokens' not in data:
        print(f"Skipping {npz_path}: missing 'tokens' field", file=sys.stderr)
        return None
    
    duration = data.get('duration_sec')
    
    return {
        'file_path': npz_path,
        'length_s': float(duration) if duration is not None else None
    }



def compute_sample_result(npz_path: str) -> Optional[SampleResult]:
    """Compute compression ratios for a single .npz file."""
    try:
        data = np.load(npz_path, allow_pickle=True)
    except Exception as e:
        print(f"Failed to load {npz_path}: {e}", file=sys.stderr)
        return None
    
    if 'tokens' not in data:
        print(f"Skipping {npz_path}: missing 'tokens' field", file=sys.stderr)
        return None
    
    tokens = data['tokens']
    num_channels, num_tokens = tokens.shape
    
    # Extract metadata
    d_val = data.get('duration_sec')
    duration = float(d_val) if d_val is not None else None
    
    # Compute audio compression ratios per channel
    compressor = make_compressor()
    channel_ratios = []
    for channel_idx in range(num_channels):
        channel_ids = tokens[channel_idx].tolist()
        channel_ratios.append(compression_ratio(channel_ids, compressor))
    
    # Compute text compression ratio if transcript exists
    text_ratio = None
    if 'transcript' in data:
        transcript = str(data['transcript'])
        text_ids = OPENAI_TOKENIZER.encode(transcript)
        if text_ids:
            text_ratio = compression_ratio(text_ids, compressor)
    
    total_tokens = sum(len(tokens[i]) for i in range(num_channels))
    
    return SampleResult(
        file_path=npz_path,
        channel_ratios=channel_ratios,
        rvq_channels=num_channels,
        total_tokens=total_tokens,
        length_s=duration,
        text_ratio=text_ratio,
    )


def iter_npz_files_recursive(path: str) -> List[str]:
    """Recursively find all .npz files."""
    if os.path.isfile(path):
        return [path] if path.endswith('.npz') else []
    
    npz_files = []
    for root, _, files in os.walk(path):
        for f in files:
            if f.endswith('.npz'):
                npz_files.append(os.path.join(root, f))
    return sorted(npz_files)


# CLI 

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute LZW compression ratios for .npz token files")
    p.add_argument('path', help='Path to a .npz file or directory (scanned recursively)')
    p.add_argument('--max-audios', type=int, help='Limit to top-N longest samples by duration')
    p.add_argument('--print-corr', action='store_true', help='Print Pearson and Spearman correlation matrices')
    return p.parse_args()


def analyze_directory(
    path: str,
    max_audios: Optional[int] = None,
    print_corr: bool = False
):
    """
    Analyze all .npz files in the given directory (recursive).
    Computes compression ratios and prints a summary table.
    """
    # Pass 1: collect all samples with their lengths
    files = iter_npz_files_recursive(path)
    if not files:
        print(f"No .npz files found at {path}")
        return
    
    sample_refs = []
    for fp in files:
        ref = summarize_file_lengths(fp)
        if ref:
            sample_refs.append(ref)
    
    if not sample_refs:
        print("No valid samples found.")
        return
    
    # Sort by length descending
    def sort_key(x: Dict[str, Any]):
        ln = x.get('length_s')
        return -(ln if isinstance(ln, (int, float)) else -1)
    
    sample_refs.sort(key=sort_key)
    
    # Limit to top-N if requested
    if max_audios is not None and max_audios > 0:
        sample_refs = [r for r in sample_refs if isinstance(r.get('length_s'), (int, float))][:max_audios]
    
    # Pass 2: compute ratios
    results: List[SampleResult] = []
    for ref in sample_refs:
        res = compute_sample_result(ref['file_path'])
        if res is not None:
            results.append(res)
    
    if not results:
        print("No results to show.")
        return
    
    # Build rows for printing
    rows = []
    for idx, r in enumerate(results, 1):
        file_name = os.path.basename(r.file_path)
        
        # Format length
        if isinstance(r.length_s, (int, float)):
            length_str = f"{float(r.length_s):.2f}"
        else:
            length_str = "-"
        
        # Format audio ratios
        ratios_str = ", ".join('inf' if v == float('inf') else f"{v:.3f}" for v in r.channel_ratios)
        
        # Format text ratio
        if r.text_ratio is None:
            text_ratio_str = "-"
        else:
            text_ratio_str = 'inf' if r.text_ratio == float('inf') else f"{r.text_ratio:.3f}"
        
        rows.append({
            '#': str(idx),
            'file': file_name,
            'length_s': length_str,
            'rvq_channels': str(r.rvq_channels),
            'audio_compression_ratios': f"[{ratios_str}]",
            'text_compression_ratio': text_ratio_str,
            '#_tokens': str(r.total_tokens),
        })
    
    # Print table
    headers = ['#', 'file', 'length_s', 'rvq_channels', 'audio_compression_ratios', 'text_compression_ratio', '#_tokens']
    widths = {}
    for h in headers:
        widths[h] = max(len(h), max(len(row[h]) for row in rows))
    
    header_line = ' | '.join(h.ljust(widths[h]) for h in headers)
    sep_line = '-+-'.join('-' * widths[h] for h in headers)
    print(header_line)
    print(sep_line)
    for row in rows:
        print(' | '.join(row[h].ljust(widths[h]) for h in headers))
    
    # Compute dataset-level correlation matrices (8 audio channels + 1 text)
    corr_cols = [f'ch{i}' for i in range(8)] + ['text']
    corr_data = []
    
    for r in results:
        # Text ratio
        text_val = r.text_ratio if r.text_ratio is not None else float('nan')
        
        row_vals = {f'ch{i}': r.channel_ratios[i] for i in range(r.rvq_channels)}
        row_vals['text'] = text_val
        corr_data.append(row_vals)
    
    if corr_data:
        corr_df = pd.DataFrame(corr_data, columns=corr_cols)
        pearson = corr_df.corr(method='pearson', min_periods=1)
        spearman = corr_df.corr(method='spearman', min_periods=1)
        
        # Print correlation matrices if requested
        if print_corr:
            def _fmt_df(df: pd.DataFrame) -> str:
                dfr = df.copy().reindex(index=corr_cols, columns=corr_cols)
                dfr = dfr.round(3)
                return dfr.to_string()
            
            print("\nPearson correlation")
            print(_fmt_df(pearson))
            print("\nSpearman correlation")
            print(_fmt_df(spearman))


def main():
    args = parse_args()
    analyze_directory(args.path, args.max_audios, args.print_corr)

if __name__ == '__main__':
    main()
