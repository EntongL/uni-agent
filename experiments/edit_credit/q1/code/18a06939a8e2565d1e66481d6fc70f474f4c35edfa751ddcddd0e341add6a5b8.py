import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * n_cols
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + base + offs, mask=mask, other=float('-inf'))
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        n_cols = x.shape[-1]
        BLOCK = triton.next_power_of_2(n_cols)
        grid = (x.shape[0],)
        _hardtanh_softmax_kernel[grid](x, out, n_cols, BLOCK=BLOCK)
        return out
