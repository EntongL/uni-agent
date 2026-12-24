import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_bias_kernel(embed_ptr, idx_ptr, bias_ptr, out_ptr,
                           num_samples, cat_features,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < num_samples
    mask_n = offs_n < cat_features
    mask2d = mask_m[:, None] & mask_n[None, :]

    # Load indices for each row in this block
    idx = tl.load(idx_ptr + offs_m, mask=mask_m, other=0)

    # Gather embedding rows: embed[idx[m], n] for each (m, n)
    # embed shape: (num_features, cat_features), row-major
    # address = idx[m] * cat_features + n
    embed_vals = tl.load(embed_ptr + idx[:, None] * cat_features + offs_n[None, :],
                         mask=mask2d, other=0.0)

    # Load bias: bias shape (1, cat_features), broadcast over m
    bias_vals = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)

    result = embed_vals + bias_vals[None, :]

    out_addr = offs_m[:, None] * cat_features + offs_n[None, :]
    tl.store(out_ptr + out_addr, result, mask=mask2d)


@triton.jit
def _embedding_no_bias_kernel(embed_ptr, idx_ptr, out_ptr,
                              num_samples, cat_features,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < num_samples
    mask_n = offs_n < cat_features
    mask2d = mask_m[:, None] & mask_n[None, :]

    idx = tl.load(idx_ptr + offs_m, mask=mask_m, other=0)

    embed_vals = tl.load(embed_ptr + idx[:, None] * cat_features + offs_n[None, :],
                         mask=mask2d, other=0.0)

    out_addr = offs_m[:, None] * cat_features + offs_n[None, :]
    tl.store(out_ptr + out_addr, embed_vals, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_features, cat_features, bias=True):
        super().__init__()
        self.cat_embed = nn.Embedding(num_features, cat_features)
        self.bias = nn.Parameter(torch.randn(1, cat_features)) if bias else None
        self.num_features = num_features
        self.cat_features = cat_features
        self.has_bias = bias

    def forward(self, x):
        num_samples = x.shape[0]
        cat_features = self.cat_features
        embed_weight = self.cat_embed.weight  # (num_features, cat_features)
        out = torch.empty((num_samples, cat_features), device=x.device, dtype=embed_weight.dtype)

        BLOCK_M = 16
        BLOCK_N = 16

        grid = (triton.cdiv(num_samples, BLOCK_M), triton.cdiv(cat_features, BLOCK_N))

        if self.has_bias:
            _embedding_bias_kernel[grid](
                embed_weight, x, self.bias, out,
                num_samples, cat_features,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
        else:
            _embedding_no_bias_kernel[grid](
                embed_weight, x, out,
                num_samples, cat_features,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
        return out
