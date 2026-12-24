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
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float("-inf"))
    # SiLU(x) = x * sigmoid(x)
    silu = x * tl.sigmoid(x)
    m = tl.max(silu, axis=0)
    # guard against all -inf rows (won't happen with SiLU on real data, but safe)
    m = tl.where(m == float("-inf"), 0.0, m)
    shifted = silu - m
    exp_shifted = tl.exp(shifted)
    sum_exp = tl.sum(exp_shifted, axis=0)
    out = shifted + tl.log(sum_exp)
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
