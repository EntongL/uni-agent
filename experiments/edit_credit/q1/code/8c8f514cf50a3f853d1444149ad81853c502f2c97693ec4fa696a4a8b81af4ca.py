import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_diag_kernel(
    x_ptr, out_ptr,
    B, N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    denom = tl.sum(e, axis=0)
    # log_softmax along dim=1: x - logsumexp
    logsumexp = x_max + tl.log(denom)
    out = x - logsumexp
    # diag: element at index == row
    diag_mask = mask & (cols == row)
    tl.store(out_ptr + row, tl.sum(tl.where(diag_mask, out, 0.0), axis=0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        diag_len = N if N < B else B
        out = torch.empty(diag_len, device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _log_softmax_diag_kernel[(B,)](
            x, out,
            B, N,
            BLOCK_N=BLOCK_N,
        )
        return out
