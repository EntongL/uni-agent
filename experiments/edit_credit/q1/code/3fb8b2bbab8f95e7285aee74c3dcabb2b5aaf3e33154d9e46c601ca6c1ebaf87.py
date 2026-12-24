import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log_softmax_kernel(
    x_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # Per-element mask: masked lane feeds -inf into the logsumexp, so that slot
    # becomes -inf and is never read back by torch.diff.  Padding lanes stay 0
    # (the platform's zero-fill convention) and never enter the logsumexp.
    xv = tl.where(mask, tl.load(x_ptr + row * N + offs, mask=mask, other=0.0), float("-inf"))
    silu = xv * tl.sigmoid(xv)  # masked slot -> 0*0.5=0 -> exp=1, harmless
    m = tl.max(silu, axis=0)
    shifted = silu - m
    exp_shifted = tl.exp(shifted)
    sum_exp = tl.sum(exp_shifted, axis=0)
    out = shifted + tl.log(sum_exp)  # masked slot -> -inf
    tl.store(out_ptr + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _silu_log_softmax_kernel[(B,)](
            x,
            out,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
