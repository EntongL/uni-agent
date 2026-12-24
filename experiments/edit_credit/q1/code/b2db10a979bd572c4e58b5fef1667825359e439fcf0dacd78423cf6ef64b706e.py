import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_erf_kernel(x_ptr, out_ptr, reduction_factor, epsilon, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('inf'))
    y = tl.min(x, axis=0)
    y = tl.math.erf(y / reduction_factor)
    y = y / epsilon
    tl.store(out_ptr + row, y)


class ModelNew(nn.Module):
    def __init__(self, reduction_factor, epsilon):
        super().__init__()
        self.reduction_factor = reduction_factor
        self.epsilon = epsilon

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
        N = x.shape[-1]
        BLOCK = triton.next_power_of_2(N)
        _min_erf_kernel[(x.shape[0],)](
            x, out, self.reduction_factor, self.epsilon, N, BLOCK=BLOCK
        )
        return out
