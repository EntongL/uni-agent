import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(N, out_ptr):
    # out[i] = tan(i / (N - 1)) for i in [0, N)  (torch.linspace(0, 1, N) then tan)
    pid = tl.program_id(0)
    offs = pid * tl.num_programs(0) + tl.arange(0, 1024)
    mask = offs < N
    denom = (N - 1).to(tl.float32)
    val = tl.where(denom > 0, offs.to(tl.float32) / denom, 0.0)
    # tan(x) = sin(x) / cos(x)
    tl.store(out_ptr + offs, tl.sin(val) / tl.cos(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.size(1)
        out = torch.empty(N, device=x.device, dtype=torch.float32)
        if N > 0:
            BLOCK = 1024
            grid = (triton.cdiv(N, BLOCK),)
            _linspace_tan_kernel[grid](N, out)
        return out
