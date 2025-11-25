# Audio Tokenization & Compression Analysis

Toolkit for tokenizing audio with **[Mimi](https://github.com/kyutai-labs/moshi)**, analyzing compression metrics, and reconstructing audio.

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download the Mimi model:**
   - Download the model checkpoint from [HuggingFace](https://huggingface.co/kyutai/moshiko-mlx-q8/blob/main/tokenizer-e351c8d8-checkpoint125.safetensors) or follow the links in the Models section of the [Moshi repository](https://github.com/kyutai-labs/moshi)
   - Place it in the `models/` directory as `mimi.safetensors`

3. **Run the full pipeline:**
   ```bash
   python pipeline.py \
       --input-dir /path/to/audio \
       --model ./models/mimi.safetensors \
       --streaming \
       --print-corr
   ```

---

## Detailed Usage

### 1. Unified Pipeline (`pipeline.py`)
**Purpose:** Runs the complete workflow: Tokenization → Analysis.

- **Input:** Directory containing audio files (`.wav`, `.flac`).
- **Output:** Directory containing `.npz` tokens + Analysis table printed to terminal.
- **Flags:**
  - `--input-dir <DIR>`: Path to audio folder.
  - `--model <PATH>`: Path to Mimi model.
  - `--streaming`: (Optional) Use streaming mode to save memory. **Recommended.**
  - `--print-corr`: (Optional) Print correlation matrices.
  - `--out-dir <DIR>`: (Optional) Custom output location. Defaults to `[input_dir]_encoded`.
  - `--max-files <N>`: (Optional) Limit number of files processed.

### 2. Encoding (`mimi/encode.py`)
**Purpose:** Converts audio files into discrete tokens.

- **Input:** Single audio file OR directory of audio files.
- **Output:** `.npz` file(s) containing tokens and metadata.
- **Flags:**
  - `--input-dir <DIR>`: Batch processing mode (Mutually exclusive with `<FILE>`).
  - `<FILE>`: Single file mode (Positional argument).
  - `--model <PATH>`: Path to Mimi model.
  - `--streaming`: (Optional) Process in chunks to save memory. **Recommended.**
  - `--out <PATH>`: (Optional) Output file or directory. Defaults to `[input_dir]_encoded`.
  - `--extensions <EXT>`: (Optional) Comma-separated extensions (default: `.flac,.wav`).

### 3. Decoding (`mimi/decode.py`)
**Purpose:** Reconstructs audio from tokens to verify quality.

- **Input:** `.npz` token file.
- **Output:** `.wav` audio file.
- **Flags:**
  - `<NPZ_FILE>`: Input token file (Positional argument).
  - `--model <PATH>`: Path to Mimi model.
  - `--out <PATH>`: (Optional) Output `.wav` path. Defaults to `[filename]_decoded.wav`.

### 4. Analysis (`analysis/metrics.py`)
**Purpose:** Calculates compression ratios and correlations.

- **Input:** Directory of `.npz` files OR single `.npz` file.
- **Output:** Formatted table of results printed to stdout.
- **Flags:**
  - `<PATH>`: Input directory or file (Positional argument).
  - `--print-corr`: (Optional) Show Pearson/Spearman correlation matrices.
  - `--max-audios <N>`: (Optional) Analyze only the top N longest files.

### 5. Long Audio Processing (Chunked)
**Purpose:** Process long audio files in chunks to avoid memory issues.

#### Encode (`mimi/encode_chunked.py`)
- **Flags:**
  - `<AUDIO_FILE>`: Input audio file (Positional argument).
  - `--model <PATH>`: Path to Mimi model.
  - `--out <PATH>`: Output `.npz` file path.
  - `--chunk-minutes <N>`: (Optional) Split audio into N-minute chunks (default: 5).
  - `--streaming`: (Optional) Use streaming encoder (default).
  - `--full`: (Optional) Force full-file encoding.

#### Decode (`mimi/decode_chunked.py`)
- **Flags:**
  - `<NPZ_FILE>`: Input token file (Positional argument).
  - `--model <PATH>`: Path to Mimi model.
  - `--out <PATH>`: (Optional) Output `.wav` file path.
  - `--chunk-minutes <N>`: (Optional) Split tokens into N-minute chunks (default: 5).
