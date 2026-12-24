import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_norm_log_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))
    sp = tl.where(mask, sp, 0.0)
    norm = tl.sqrt(tl.sum(sp * sp, axis=0))
    result = tl.log(norm)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _softplus_norm_log_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
