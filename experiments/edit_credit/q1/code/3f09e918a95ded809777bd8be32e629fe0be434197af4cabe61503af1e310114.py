import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_bias_kernel(embed_ptr, idx_ptr, bias_ptr, out_ptr,
                           num_samples, cat_features,
                           BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    k_offsets = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    m_mask = m_offsets < num_samples
    k_mask = k_offsets < cat_features

    # Load indices for this block of samples
    idx = tl.load(idx_ptr + m_offsets, mask=m_mask, other=0)

    # Gather embedding rows: embed[idx[m], k]
    # embed shape: (num_features, cat_features)
    # For each sample m, row = idx[m], col = k
    # We need to load embed[idx[m_i], k_j] for each (m_i, k_j)
    # Build 2D index: idx[m_i] * cat_features + k_j
    idx_2d = idx[:, None]  # (BLOCK_M, 1)
    k_2d = k_offsets[None, :]  # (1, BLOCK_K)
    embed_2d_idx = idx_2d * cat_features + k_2d  # (BLOCK_M, BLOCK_K)

    mask_2d = m_mask[:, None] & k_mask[None, :]
    vals = tl.load(embed_ptr + embed_2d_idx, mask=mask_2d, other=0.0)

    # Load bias: bias shape (1, cat_features), broadcast over m
    bias_vals = tl.load(bias_ptr + k_offsets, mask=k_mask, other=0.0)  # (BLOCK_K,)
    vals = vals + bias_vals[None, :]

    # Store output
    out_2d_idx = m_offsets[:, None] * cat_features + k_offsets[None, :]
    tl.store(out_ptr + out_2d_idx, vals, mask=mask_2d)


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
        embed_weight = self.cat_embed.weight  # (num_features, cat_features)
        out = torch.empty((num_samples, cat_features), device=x.device, dtype=embed_weight.dtype)

        BLOCK_M = 16
        BLOCK_K = triton.next_power_of_2(cat_features)
        grid = (triton.cdiv(num_samples, BLOCK_M), triton.cdiv(cat_features, BLOCK_K))

        if self._has_bias:
            _embedding_bias_kernel[grid](
                embed_weight, x, self.bias, out,
                num_samples, cat_features,
                BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
            )
        else:
            # No bias: use a zero bias tensor
            zero_bias = torch.zeros((1, cat_features), device=x.device, dtype=embed_weight.dtype)
            _embedding_bias_kernel[grid](
                embed_weight, x, zero_bias, out,
                num_samples, cat_features,
                BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
            )
        return out
