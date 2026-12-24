import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_cos_kernel(X_PTR, OUT_PTR, n_elements,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_PTR + offsets, mask=mask)
    x = tl.floor(x)
    x = tl.cos(x)
    tl.store(OUT_PTR + offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x_shape = x.shape
        x_contig = x.contiguous()
        x_flat = x_contig.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _floor_cos_kernel[grid](x_flat, out, n_elements,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x_shape)
