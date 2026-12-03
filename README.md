# Project 1: Image Encoder in NumPy

Pure-NumPy implementation of the forward pass of the **OpenCLIP ViT-B-32**
image encoder (the CLIP vision tower).

Given a preprocessed image tensor `[B, 3, 224, 224]`, it returns one unit-length
512-dimensional feature vector per image: `[B, 512]`.

No training, PyTorch, GPU, or network is required — only NumPy and Pillow.

## Requirements

- Python 3.9+
- `numpy >= 1.24, < 3`
- `Pillow >= 9.2`

```bash
python -m pip install -r requirements.txt
```

## Quick start

```bash
# Run the full staged numerical check (every stage passes)
python check.py --stage all

# Generate output tokens for the supplied images
python run.py --output output_tokens.npz

# Run on your own images
python run.py --images path/to/a.jpg path/to/b.png --output my_tokens.npz
```

> The model weights (`weights/image_encoder.npz`) and reference data
> (`assets/`) are **not** committed to this repository; place them from the
> course attachment beside the scripts before running.

## What is implemented

`image_encoder.py` contains the six completed TODO tasks:

| Task | Method | Function |
|------|--------|----------|
| TODO-01 | `ImageEncoder.patchify` | split an image into 49 patches |
| TODO-02 | `MultiHeadAttention.split_heads` | split the feature axis into heads |
| TODO-03 | `MultiHeadAttention.__call__` | attention scores, mixing, projection |
| TODO-04 | `TransformerBlock.__call__` | attention + MLP + two residuals |
| TODO-05 | `ImageEncoder.embed` | patch projection, CLS, positions |
| TODO-06 | `ImageEncoder.__call__` | CLS selection and output head |

## Numerical results

`python check.py --stage all` passes every stage. The final `output` stage has a
max-abs error of **5.4e-7** (tolerance 2e-5), matching the independent FP32
reference.

## File structure

```
.
├── image_encoder.py     # student implementation (six TODOs)
├── helpers.py           # provided numerical helpers (LayerNorm, GELU, softmax)
├── preprocess_image.py  # provided image preprocessing
├── runtime.py           # provided asset loading
├── run.py               # command-line entry point
├── check.py             # staged numerical checks
├── config.json          # model configuration
├── requirements.txt     # dependencies
└── README.md
```

## Acknowledgements

The model architecture follows OpenCLIP ViT-B-32. The helper scripts
(`helpers.py`, `preprocess_image.py`, `runtime.py`, `run.py`, `check.py`) are
part of the course attachment.
