import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_bias_kernel(embed_weight, indices, bias, out,
                           num_samples, cat_features,
                           HAS_BIAS: tl.constexpr,
                           BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    m_start = pid_m * BLOCK_M
    k_start = pid_k * BLOCK_K

    m_offsets = m_start + tl.arange(0, BLOCK_M)
    k_offsets = k_start + tl.arange(0, BLOCK_K)

    m_mask = m_offsets < num_samples
    k_mask = k_offsets < cat_features

    # Load indices for this block of samples
    idx = tl.load(indices + m_offsets, mask=m_mask, other=0)

    # Load embedding rows: embed_weight[idx, k_offsets]
    # embed_weight shape: (num_features, cat_features)
    # For each sample m, row = idx[m], cols = k_offsets
    weights = tl.load(embed_weight + idx[:, None] * cat_features + k_offsets[None, :],
                      mask=m_mask[:, None] & k_mask[None, :], other=0.0)

    if HAS_BIAS:
        b = tl.load(bias + k_offsets, mask=k_mask, other=0.0)
        weights = weights + b[None, :]

    tl.store(out + m_offsets[:, None] * cat_features + k_offsets[None, :], weights,
             mask=m_mask[:, None] & k_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_features, cat_features, bias=True):
        super().__init__()
        self.cat_embed = nn.Embedding(num_features, cat_features)
        self.bias = nn.Parameter(torch.randn(1, cat_features)) if bias else None
        self._num_features = num_features
        self._cat_features = cat_features
        self._has_bias = bias

    def forward(self, x):
        num_samples = x.shape[0]
        cat_features = self._cat_features
        out = torch.empty((num_samples, cat_features), dtype=self.cat_embed.weight.dtype, device=x.device)

        BLOCK_M = min(triton.next_power_of_2(num_samples), 64)
        BLOCK_K = min(triton.next_power_of_2(cat_features), 64)

        grid = (triton.cdiv(num_samples, BLOCK_M), triton.cdiv(cat_features, BLOCK_K))

        _embedding_bias_kernel[grid](
            self.cat_embed.weight, x, self.bias if self._has_bias else self.cat_embed.weight,
            out,
            num_samples, cat_features,
            HAS_BIAS=self._has_bias,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        )
        return out
