import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_tanh_kernel(x_ptr, out_ptr, L, BLOCK: tl.constexpr):
    # out is a flat buffer of length L*L*2. C-order flatten of
    # stack(meshgrid(x,x), dim=2): for i in [0,L), j in [0,L) emit (x[i], x[j]).
    # flat index k -> pair p = k // 2, sub = k % 2
    #   i = p // L, j = p % L
    #   value = x[i] if sub == 0 else x[j]
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = L * L * 2
    mask = offs < total
    p = offs // 2
    sub = offs % 2
    i = p // L
    j = p % L
    xi = tl.load(x_ptr + i, mask=mask, other=0.0)
    xj = tl.load(x_ptr + j, mask=mask, other=0.0)
    val = tl.where(sub == 0, xi, xj)
    tl.store(out_ptr + offs, tl.math.tanh(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        L = x.shape[0]
        flat = torch.empty((L * L * 2,), device=x.device, dtype=x.dtype)
        total = L * L * 2
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _meshgrid_stack_tanh_kernel[grid](x, flat, L, BLOCK=BLOCK)
        return flat.reshape(-1, self.in_features)
