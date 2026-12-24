import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_bias_kernel(embed_ptr, bias_ptr, idx_ptr, out_ptr,
                           cat_features, has_bias,
                           BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    idx = tl.load(idx_ptr + pid_m)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_n = offs_n < cat_features
    embed_vals = tl.load(embed_ptr + idx * cat_features + offs_n, mask=mask_n)
    if has_bias:
        bias_vals = tl.load(bias_ptr + offs_n, mask=mask_n)
        embed_vals = embed_vals + bias_vals
    tl.store(out_ptr + pid_m * cat_features + offs_n, embed_vals, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, num_features, cat_features, bias=True):
        super().__init__()
        self.cat_embed = nn.Embedding(num_features, cat_features)
        self.bias = nn.Parameter(torch.randn(1, cat_features)) if bias else None
        self._cat_features = cat_features

    def forward(self, x):
        embed_weight = self.cat_embed.weight
        num_samples = x.shape[0]
        cat_features = self._cat_features
        out = torch.empty((num_samples, cat_features), device=x.device, dtype=embed_weight.dtype)
        BLOCK_SIZE = triton.next_power_of_2(cat_features)
        grid = (num_samples, triton.cdiv(cat_features, BLOCK_SIZE))
        has_bias = self.bias is not None
        bias_arg = self.bias if has_bias else embed_weight
        _embedding_bias_kernel[grid](
            embed_weight, bias_arg, x, out,
            cat_features, has_bias,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
