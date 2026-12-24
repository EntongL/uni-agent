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

    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    k_offsets = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    m_mask = m_offsets < num_samples
    k_mask = k_offsets < cat_features

    idx = tl.load(indices + m_offsets, mask=m_mask, other=0)

    # gather rows: embed_weight[idx[i], k_offsets]
    weight_ptrs = embed_weight + idx[:, None] * cat_features + k_offsets[None, :]
    mask2d = m_mask[:, None] & k_mask[None, :]
    vals = tl.load(weight_ptrs, mask=mask2d, other=0.0)

    if HAS_BIAS:
        bias_vals = tl.load(bias + k_offsets, mask=k_mask, other=0.0)
        vals = vals + bias_vals[None, :]

    out_ptrs = out + m_offsets[:, None] * cat_features + k_offsets[None, :]
    tl.store(out_ptrs, vals, mask=mask2d)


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
        weight = self.cat_embed.weight
        out = torch.empty((num_samples, cat_features), dtype=weight.dtype, device=x.device)
        BLOCK_M = 16
        BLOCK_K = max(triton.next_power_of_2(cat_features), 2)
        grid = (triton.cdiv(num_samples, BLOCK_M), triton.cdiv(cat_features, BLOCK_K))
        if self._has_bias:
            _embedding_bias_kernel[grid](
                weight, x, self.bias, out,
                num_samples, cat_features,
                HAS_BIAS=True,
                BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
            )
        else:
            # pass weight as dummy bias (unused when HAS_BIAS=False)
            _embedding_bias_kernel[grid](
                weight, x, weight, out,
                num_samples, cat_features,
                HAS_BIAS=False,
                BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
            )
        return out
