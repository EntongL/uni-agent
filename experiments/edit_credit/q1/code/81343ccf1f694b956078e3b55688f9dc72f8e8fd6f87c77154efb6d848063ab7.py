import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_diag_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    denom = tl.sum(e, axis=0)
    log_softmax = tl.log(e) - tl.log(denom)
    diag = tl.sum(tl.where(cols == row, log_softmax, 0.0), axis=0)
    tl.store(out_ptr + row, diag)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty(B, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(N)
        _log_softmax_diag_kernel[(B,)](
            x, out, N, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
