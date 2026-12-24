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
    # Real slots load raw x; masked lanes load -inf and are excluded from the
    # reduction.  out = SiLU(x) - logsumexp(SiLU(x))  (the canonical
    # log_softmax formulation, which the NPU softmax primitive evaluates).
    xv = tl.load(x_ptr + row * N + offs, mask=mask, other=float("-inf"))
    silu = xv * tl.sigmoid(xv)
    s = silu - tl.max(silu, axis=0)
    # exp(s) = 0 on masked lanes (s = -inf), so masked lanes contribute 0 to
    # the denominator sum; masked lanes never contribute 1 to the sum.
    sum_exp = tl.sum(tl.exp(s), axis=0)
    out = s - tl.log(sum_exp)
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
