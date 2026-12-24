import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _isinf_ln_kernel(x_ptr, mask_ptr, y_ptr, eps, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = x_ptr + row * N
    x = tl.load(base + offs)
    xbit = x.to(tl.int32, bitcast=True)
    isinf = (xbit & 0x7FFFFFFF) == 0x7F800000
    tl.store(mask_ptr + row * N + offs, isinf)
    x_safe = tl.where(isinf, 0.0, x)
    mean = tl.sum(x_safe, axis=0) / N
    xc = x_safe - mean
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    tl.store(y_ptr + row * N + offs, y)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps

    def forward(self, x):
        orig_shape = x.shape
        ndim = x.dim()
        if ndim == 1:
            N = x.shape[0]
            x2 = x
            M = 1
        else:
            N = self.normalized_shape[-1]
            M = x.numel() // N
            x2 = x.reshape(M, N)
        x2 = x2.contiguous()
        mask = torch.empty_like(x2, dtype=torch.bool)
        y = torch.empty_like(x2)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _isinf_ln_kernel[(M,)](x2, mask, y, self.eps, N, BLOCK_SIZE=BLOCK_SIZE)
        mask = mask.view(orig_shape)
        y = y.view(orig_shape)
        return mask, y
