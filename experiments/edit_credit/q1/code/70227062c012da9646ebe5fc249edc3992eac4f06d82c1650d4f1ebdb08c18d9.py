import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(embed_ptr, indices_ptr, bias_ptr, out_ptr,
                      n_samples, dim, has_bias, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < dim
    idx = tl.load(indices_ptr + row)
    val = tl.load(embed_ptr + idx * dim + offs, mask=mask)
    if has_bias:
        b = tl.load(bias_ptr + offs, mask=mask)
        val = val + b
    tl.store(out_ptr + row * dim + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, cat_features, bias=True):
        super().__init__()
        self.num_features = num_features
        self.cat_features = cat_features
        self.has_bias = bias
        self.cat_embed = nn.Embedding(num_features, cat_features)
        self.bias = nn.Parameter(torch.randn(1, cat_features)) if bias else None

    def forward(self, x):
        embed = self.cat_embed.weight
        out = torch.empty((x.shape[0], self.cat_features),
                          dtype=embed.dtype, device=embed.device)
        dim = self.cat_features
        BLOCK_SIZE = triton.next_power_of_2(dim)
        _embedding_kernel[(x.shape[0],)](
            embed, x, self.bias, out,
            x.shape[0], dim, self.has_bias,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
