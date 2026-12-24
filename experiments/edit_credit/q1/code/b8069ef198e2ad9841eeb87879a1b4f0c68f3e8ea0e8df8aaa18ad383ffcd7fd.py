import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_tanh_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # Reproduce reference:
    #   a, b = meshgrid(x, x)      # a[i,j]=x[i], b[i,j]=x[j]
    #   s = stack([a, b], dim=2)   # s[i,j,0]=x[i], s[i,j,1]=x[j]
    #   flat = s.reshape(-1, in_features); out = tanh(flat)
    # Flatten order: off = i*(n*2) + j*2 + c  (c in {0,1})
    #   c = off % 2 ; j = (off//2) % n ; i = (off//2) // n
    #   val = x[i] if c == 0 else x[j]
    total = n * n * 2
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    c = off % 2
    ij = off // 2
    j = ij % n
    i = ij // n
    val = tl.where(c == 0, tl.load(x_ptr + i, mask=mask, other=0.0),
                   tl.load(x_ptr + j, mask=mask, other=0.0))
    tl.store(out_ptr + off, tl.math.tanh(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.reshape(-1)
        n = x.numel()
        numel = n * n * 2
        out = torch.empty((numel,), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _meshgrid_stack_tanh_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out.reshape(-1, self.in_features)
