import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # exp(softmax(x, dim=1)) in fp32.
    # One fused Triton kernel per row: shift by row max, exp, normalize,
    # then elementwise exp. All math stays in fp32 to avoid any fp32->fp64
    # cast, which the target HIR pipeline does not support.
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask)
    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, 0)
    p = e / s
    r = tl.exp(p)
    tl.store(out_ptr + row * N + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        _softmax_exp_kernel[(M,)](x, out, N, BLOCK_SIZE=triton.next_power_of_2(N))
        return out
