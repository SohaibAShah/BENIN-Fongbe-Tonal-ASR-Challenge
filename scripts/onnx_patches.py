"""Mathematically equivalent rewrites of Wav2Vec2-BERT that run faster as INT8 ONNX on CPU.

1. Pointwise and adapter convolutions become nn.Linear (MatMul), so dynamic quantization covers their weights.
2. The relative-key position bias scores the query against the 73 distance embeddings once and gathers by
   distance, instead of an einsum against an (L, L, d) tensor.
"""
import torch
from torch import nn
from transformers.models.wav2vec2_bert import modeling_wav2vec2_bert as M


def _linear(weight, bias):
    lin = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
    lin.weight = nn.Parameter(weight.detach().clone())
    if bias is not None:
        lin.bias = nn.Parameter(bias.detach().clone())
    return lin


class PointwiseConv(nn.Module):
    """Conv1d(kernel=1) on (B, C, T)."""

    def __init__(self, conv: nn.Conv1d):
        super().__init__()
        assert conv.kernel_size == (1,) and conv.stride == (1,) and conv.padding == (0,) and conv.groups == 1
        self.linear = _linear(conv.weight[:, :, 0], conv.bias)

    def forward(self, x):
        return self.linear(x.transpose(1, 2)).transpose(1, 2)


class StridedConv(nn.Module):
    """Conv1d(kernel=3, stride=2, padding=1) on (B, C, T) as a Linear over the 3 stacked input frames."""

    def __init__(self, conv: nn.Conv1d):
        super().__init__()
        assert conv.kernel_size == (3,) and conv.stride == (2,) and conv.padding == (1,) and conv.groups == 1
        w = conv.weight  # (out, in, 3) -> (out, 3 * in), frame-major
        self.linear = _linear(w.permute(0, 2, 1).reshape(w.shape[0], -1), conv.bias)

    def forward(self, x):
        p = nn.functional.pad(x, (1, 1)).transpose(1, 2)  # (B, T + 2, C)
        last = p[:, 2::2]
        n = last.shape[1]
        frames = torch.cat((p[:, 0::2][:, :n], p[:, 1::2][:, :n], last), dim=-1)
        return self.linear(frames).transpose(1, 2)


def _relative_key(module, query, key):
    batch, heads, q_len, dim = query.shape
    k_len = key.shape[2]
    table = module.distance_embedding.weight.to(dtype=query.dtype)
    n_pos = table.shape[0]
    scores = torch.einsum("bhld,kd->bhlk", query, table)  # (B, H, L, 73), fp32 as in the original
    l_ids = torch.arange(q_len, device=query.device).view(-1, 1)
    r_ids = torch.arange(k_len, device=query.device).view(1, -1)
    distance = torch.clamp(r_ids - l_ids, -module.left_max_position_embeddings, module.right_max_position_embeddings)
    flat = (l_ids * n_pos + distance + module.left_max_position_embeddings).reshape(-1)
    bias = scores.reshape(batch, heads, -1).index_select(2, flat).reshape(batch, heads, q_len, k_len)
    return query, bias * module.scaling


def patch(model):
    """Rewrite a Wav2Vec2BertForCTC in place."""
    M._apply_relative_key_position_encoding = _relative_key
    encoder = model.wav2vec2_bert.encoder
    for layer in encoder.layers:
        conv = layer.conv_module
        conv.pointwise_conv1 = PointwiseConv(conv.pointwise_conv1)
        conv.pointwise_conv2 = PointwiseConv(conv.pointwise_conv2)
    for layer in model.wav2vec2_bert.adapter.layers:
        layer.residual_conv = StridedConv(layer.residual_conv)
        layer.self_attn_conv = StridedConv(layer.self_attn_conv)
    return model.eval()
