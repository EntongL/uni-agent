import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_isinf_kernel(x_ptr, out_ptr, mask_ptr, eps, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    x = tl.load(x_ptr + row * N + cols)
    mask = tl.isinf(x)
    mean = tl.sum(x) / N
    diff = x - mean
    var = tl.sum(diff * diff) / N
    y = diff / tl.sqrt(var + eps)
    tl.store(out_ptr + row * N + cols, y)
    tl.store(mask_ptr + row * N + cols, mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        mask = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = self.normalized_shape[0]
        _layernorm_isinf_kernel[(x.shape[0],)](x, out, mask, self.eps, N=n)
        return mask, out
