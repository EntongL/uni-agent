import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_bias_kernel(embed_weight, bias, idx, out,
                           num_samples, cat_features,
                           BLOCK_S: tl.constexpr, BLOCK_F: tl.constexpr):
    pid_s = tl.program_id(0)
    pid_f = tl.program_id(1)

    s_offsets = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    f_offsets = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)

    s_mask = s_offsets < num_samples
    f_mask = f_offsets < cat_features

    # Load indices for this tile of samples
    idx_vals = tl.load(idx + s_offsets, mask=s_mask, other=0)

    # Load embedding rows: embed_weight[idx_vals, f_offsets]
    # Shape: (BLOCK_S, BLOCK_F)
    emb_ptrs = embed_weight + idx_vals[:, None] * cat_features + f_offsets[None, :]
    mask2d = s_mask[:, None] & f_mask[None, :]
    emb_vals = tl.load(emb_ptrs, mask=mask2d, other=0.0)

    # Load bias: shape (1, cat_features) -> broadcast to (BLOCK_S, BLOCK_F)
    bias_ptrs = bias + f_offsets
    bias_vals = tl.load(bias_ptrs, mask=f_mask, other=0.0)

    # Add bias
    result = emb_vals + bias_vals[None, :]

    # Store output
    out_ptrs = out + s_offsets[:, None] * cat_features + f_offsets[None, :]
    tl.store(out_ptrs, result, mask=mask2d)


@triton.jit
def _embedding_no_bias_kernel(embed_weight, idx, out,
                              num_samples, cat_features,
                              BLOCK_S: tl.constexpr, BLOCK_F: tl.constexpr):
    pid_s = tl.program_id(0)
    pid_f = tl.program_id(1)

    s_offsets = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    f_offsets = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)

    s_mask = s_offsets < num_samples
    f_mask = f_offsets < cat_features

    idx_vals = tl.load(idx + s_offsets, mask=s_mask, other=0)

    emb_ptrs = embed_weight + idx_vals[:, None] * cat_features + f_offsets[None, :]
    mask2d = s_mask[:, None] & f_mask[None, :]
    emb_vals = tl.load(emb_ptrs, mask=mask2d, other=0.0)

    out_ptrs = out + s_offsets[:, None] * cat_features + f_offsets[None, :]
    tl.store(out_ptrs, emb_vals, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_features, cat_features, bias=True):
        super().__init__()
        self.cat_embed = nn.Embedding(num_features, cat_features)
        self.bias = nn.Parameter(torch.randn(1, cat_features)) if bias else None
        self.num_features = num_features
        self.cat_features = cat_features

    def forward(self, x):
        num_samples = x.shape[0]
        cat_features = self.cat_features
        embed_weight = self.cat_embed.weight
        out = torch.empty((num_samples, cat_features), device=x.device, dtype=embed_weight.dtype)

        BLOCK_S = 16
        BLOCK_F = 16

        grid = (triton.cdiv(num_samples, BLOCK_S), triton.cdiv(cat_features, BLOCK_F))

        if self.bias is not None:
            _embedding_bias_kernel[grid](
                embed_weight, self.bias, x, out,
                num_samples, cat_features,
                BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F,
            )
        else:
            _embedding_no_bias_kernel[grid](
                embed_weight, x, out,
                num_samples, cat_features,
                BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F,
            )
        return out
