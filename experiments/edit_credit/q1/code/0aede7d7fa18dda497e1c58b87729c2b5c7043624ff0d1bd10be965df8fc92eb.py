import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(out_ptr, N, BLOCK: tl.constexpr):
    # out has shape (batch, N); each row is identical: tan(linspace(0,1,N))
    # Compute the 1D linspace-tan vector once per program (program 0 per row)
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    # linspace(0, 1, N): value i is i/(N-1) for N>1
    denom = tl.maximum(N - 1, 1)
    vals = cols.to(tl.float32) / denom
    result = tl.math.tan(vals)
    # store to out[row, cols]
    out_ptr += row * N
    tl.store(out_ptr + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, features = x.size(0), x.size(1)
        out = torch.empty((batch, features), device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(features)
        _linspace_tan_kernel[(batch,)](out, features, BLOCK=BLOCK)
        return out
