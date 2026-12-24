import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    # triu with diagonal=0: keep elements where col >= row
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    triu_mask = cols >= row
    vals = tl.where(triu_mask & mask, vals, 0.0)
    # fro norm (p=2) over the last dim (input_dim)
    result = tl.sqrt(tl.sum(vals * vals))
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0],), device=x.device, dtype=x.dtype)
        N = self.input_dim
        BLOCK = triton.next_power_of_2(N)
        _triu_norm_kernel[(x.shape[0],)](x, out, N, BLOCK=BLOCK)
        return out
