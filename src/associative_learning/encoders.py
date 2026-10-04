"""Frozen encoders: MNIST images -> ViT, AudioMNIST clips -> AST.

Both return 768-d pooled embeddings. They are **never** fine-tuned — the
symmetric recurrent core is trained on top of these fixed vectors, per
research.md (Task B: "frozen, pre-trained encoders").

Memory note: the dev GPU has 8 GB and OOMs with both models resident, so
callers should encode all images, free, then all audio (see pipeline.py).
"""

from __future__ import annotations

import io
import wave
from collections.abc import Callable, Sequence

import numpy as np
import torch
from PIL import Image

from . import config

FbankTransform = Callable[[torch.Tensor, list[int], Sequence[int]], torch.Tensor]


def resolve_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def decode_png_gray(png_bytes: bytes) -> np.ndarray:
    """Decode an MNIST PNG to a (28, 28) uint8 grayscale array."""
    img = Image.open(io.BytesIO(png_bytes)).convert("L")
    return np.asarray(img, dtype=np.uint8)


def _as_rgb_array(gray: np.ndarray) -> np.ndarray:
    """MNIST ships 28x28 grayscale; replicate to 3-channel RGB for ViT."""
    return np.stack([gray] * 3, axis=-1)


def _decode_wav(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode 16-bit mono PCM WAV bytes to float32 in [-1, 1]."""
    with wave.open(io.BytesIO(wav_bytes)) as w:
        sr = w.getframerate()
        frames = w.readframes(w.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm, sr


def load_wav_16k(wav_bytes: bytes) -> np.ndarray:
    """Decode WAV bytes and resample to the AST rate."""
    import soxr

    pcm, sr = _decode_wav(wav_bytes)
    if sr != config.AUDIO_TARGET_SR:
        pcm = soxr.resample(pcm, sr, config.AUDIO_TARGET_SR).astype(np.float32)
    return pcm


def n_fbank_frames(n_samples: int) -> int:
    """Real (unpadded) Kaldi fbank frames for a 16 kHz clip: 25 ms window, 10 ms hop."""
    return int(min(1024, max(1, 1 + (n_samples - 400) // 160)))


def _ast_feature_extractor():
    from transformers import ASTFeatureExtractor

    return ASTFeatureExtractor.from_pretrained(config.AUDIO_ENCODER, token=config.HF_TOKEN)


def audio_fbanks(wavs: list[np.ndarray]) -> np.ndarray:
    """Normalised AST input fbanks (N, 1024, 128) for 16 kHz waveforms, no model run."""
    fe = _ast_feature_extractor()
    return fe(wavs, sampling_rate=config.AUDIO_TARGET_SR, return_tensors="np")["input_values"]


def silence_fbank() -> np.ndarray:
    """Per-mel-bin normalised fbank value of digital silence, shape (128,)."""
    return audio_fbanks([np.zeros(config.AUDIO_TARGET_SR, dtype=np.float32)])[0, 0]


def _pool(hidden: torch.Tensor, mode: str = "mean") -> torch.Tensor:
    """Pool `last_hidden_state` (B, T, D) to (B, D).

    We deliberately do NOT use `pooler_output`: `google/vit-base-patch16-224`
    ships a classification head and no pooler weights, so its pooler is
    randomly initialised (non-reproducible). Pooling the transformer body uses
    only pretrained weights and is symmetric across modalities.
    """
    if mode == "cls":
        return hidden[:, 0]
    if mode == "mean":
        return hidden.mean(dim=1)
    raise ValueError(f"unknown pooling mode: {mode}")


def _pool_masked(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked mean over tokens, ignoring padding. (B, T, D), (B, T) -> (B, D)."""
    m = mask.to(hidden.dtype).unsqueeze(-1)
    return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def _ast_token_mask(n_samples: list[int]) -> torch.Tensor:
    """Attention mask over AST tokens for variable-length audio.

    AST pads every clip to 1024 mel frames (10.24 s) — but AudioMNIST clips are
    ~0.65 s, i.e. ~94% padding. Unmasked mean-pooling averages ~6 real tokens
    with ~1210 silent ones, collapsing all clips to near-identical vectors.
    Masking restricts pooling to real audio.

    Token layout is `index = 2 + f * TIME_TOK + t` (two CLS tokens, then 12
    frequency bins, time varying fastest) — verified empirically against the
    model by correlating token activations with clip duration.
    """
    import math

    time_tok, freq_tok, n_mel = 101, 12, 1024
    total = 2 + time_tok * freq_tok
    hop = 160  # 10 ms at 16 kHz
    mask = torch.zeros(len(n_samples), total)
    mask[:, :2] = 1.0  # CLS tokens are always valid
    for b, n in enumerate(n_samples):
        mel = min(n_mel, max(1, math.ceil(n / hop)))
        t = int(min(time_tok, max(1, (mel - 16) // 10 + 1)))
        for f in range(freq_tok):
            base = 2 + f * time_tok
            mask[b, base : base + t] = 1.0
    return mask


def encode_images(
    png_bytes_list: list[bytes],
    batch_size: int | None = None,
    desc: str = "images (ViT)",
) -> np.ndarray:
    """Encode PNG bytes with frozen ViT. Returns (N, 768)."""
    return encode_image_arrays(
        [decode_png_gray(b) for b in png_bytes_list], batch_size=batch_size, desc=desc
    )


def encode_image_arrays(
    arrs: list[np.ndarray],
    batch_size: int | None = None,
    desc: str = "images (ViT)",
) -> np.ndarray:
    """Encode (28, 28) uint8 grayscale arrays with frozen ViT. Returns (N, 768)."""
    from tqdm.auto import tqdm
    from transformers import ViTImageProcessor, ViTModel

    device = resolve_device()
    batch_size = batch_size or config.IMAGE_BATCH

    proc = ViTImageProcessor.from_pretrained(config.IMAGE_ENCODER, token=config.HF_TOKEN)
    model = ViTModel.from_pretrained(config.IMAGE_ENCODER, token=config.HF_TOKEN)
    model = model.eval().to(device)

    out: list[np.ndarray] = []
    starts = range(0, len(arrs), batch_size)
    with torch.no_grad():
        for i in tqdm(
            starts, total=len(starts), desc=desc, unit="batch", dynamic_ncols=True
        ):
            arrays = [_as_rgb_array(a) for a in arrs[i : i + batch_size]]
            inputs = proc(images=arrays, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                hidden = model(**inputs).last_hidden_state
            emb = _pool(hidden.float(), config.POOLING)
            out.append(emb.cpu().numpy())

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out, axis=0)


def encode_audio(
    wav_bytes_list: list[bytes],
    batch_size: int | None = None,
    desc: str = "audio (AST)",
    fbank_transform: FbankTransform | None = None,
) -> np.ndarray:
    """Encode WAV bytes with frozen AST. Returns (N, 768).

    Resamples to 16 kHz; ASTFeatureExtractor performs the log-Mel itself.
    `fbank_transform(input_values, n_samples, indices)` may rewrite the
    normalised (B, 1024, 128) fbank before AST sees it; `indices` are the
    batch's positions in `wav_bytes_list`, so per-sample seeding is stable.
    """
    from tqdm.auto import tqdm
    from transformers import ASTModel

    device = resolve_device()
    batch_size = batch_size or config.AUDIO_BATCH

    fe = _ast_feature_extractor()
    model = ASTModel.from_pretrained(config.AUDIO_ENCODER, token=config.HF_TOKEN)
    model = model.eval().to(device)

    out: list[np.ndarray] = []
    starts = range(0, len(wav_bytes_list), batch_size)
    with torch.no_grad():
        for i in tqdm(
            starts, total=len(starts), desc=desc, unit="batch", dynamic_ncols=True
        ):
            chunk = wav_bytes_list[i : i + batch_size]
            wavs = [load_wav_16k(b) for b in chunk]
            inputs = fe(
                wavs, sampling_rate=config.AUDIO_TARGET_SR, return_tensors="pt"
            ).to(device)
            if fbank_transform is not None:
                inputs["input_values"] = fbank_transform(
                    inputs["input_values"], [len(w) for w in wavs],
                    range(i, i + len(chunk)),
                )
            if config.AUDIO_MASK_PADDING:
                # Restrict attention+pooling to real audio; see _ast_token_mask.
                mask = _ast_token_mask([len(w) for w in wavs]).to(device).long()
                hidden = model(
                    input_values=inputs["input_values"], attention_mask=mask
                ).last_hidden_state
                emb = _pool_masked(hidden.float(), mask)
            else:
                hidden = model(**inputs).last_hidden_state
                emb = _pool(hidden.float(), config.POOLING)
            out.append(emb.cpu().numpy())

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out, axis=0)


# Silence unused-import warnings from the libfix bootstrap ordering.
_ = torch
