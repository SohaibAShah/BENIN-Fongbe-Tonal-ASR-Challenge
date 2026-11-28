"""NumPy-only copy of the SeamlessM4T front end used by w2v-BERT 2.0 (Kaldi-style log-mel, per-bin
normalisation, 2-frame stacking), so that inference needs neither transformers nor PyTorch.
The mel filters and window are saved by scripts/export_onnx.py (features.npz)."""
import numpy as np


def features(audio: np.ndarray, mel_filters: np.ndarray, window: np.ndarray) -> np.ndarray:
    """16 kHz mono float audio -> (1, frames // 2, 160) float32."""
    x = np.asarray(audio, dtype=np.float32) * (2 ** 15)
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160].astype(np.float64)
    frames = frames - frames.mean(axis=1, keepdims=True)          # remove DC offset
    emph = np.empty_like(frames)
    emph[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]           # pre-emphasis
    emph[:, 0] = frames[:, 0] * (1 - 0.97)
    spec = np.abs(np.fft.rfft(emph * window, n=512, axis=1)) ** 2
    mel = np.log(np.maximum(spec @ mel_filters, 1.192092955078125e-07)).astype(np.float32)
    mel = (mel - mel.mean(0)) / np.sqrt(mel.var(0, ddof=1) + 1e-7)
    if len(mel) % 2:
        mel = np.concatenate([mel, np.ones((1, mel.shape[1]), mel.dtype)])  # processor padding value
    return mel.reshape(1, len(mel) // 2, -1).astype(np.float32)
