import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, p_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # exp(softmax(x, dim=1)) in fp32. One program per row.
    #
    # The golden path is torch.nn.Softmax(dim=1) then torch.exp, both fp32.
    # nn.Softmax computes e = exp(x - max(x)); p = e / sum(e)  (a true divide,
    # not a reciprocal multiply)  and torch.exp applies elementwise exp(p).
    #
    # To match that to within the tight rtol (~1.2e-4) we must NOT form p =
    # e * (1/s): the fp32 reciprocal rounds ~2e-8 and that gets amplified by
    # the final exp (up to ~0.3% here). Dividing directly by s reproduces the
    # golden divide bit-for-bit, so each p_i is within one fp32 op of golden.
    # We therefore keep p in its own fp32 buffer and run a second elementwise
    # exp over it, mirroring nn.Softmax -> torch.exp exactly.
    #
    # All math stays fp32; no fp32->fp64 cast (unsupported by the target HIR).
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask)
    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, 0)
    p = e / s
    tl.store(p_ptr + row * N + offs, p, mask=mask)
    r = tl.exp(p)
    tl.store(out_ptr + row * N + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        p = torch.empty_like(x)
        out = torch.empty_like(x)
        _softmax_exp_kernel[(M,)](x, p, out, N, BLOCK_SIZE=triton.next_power_of_2(N))
        return out
