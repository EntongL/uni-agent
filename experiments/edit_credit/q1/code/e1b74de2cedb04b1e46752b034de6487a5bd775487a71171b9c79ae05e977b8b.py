import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish(t):
    # mish(t) = t * tanh(ln(1 + exp(t)))
    # = t * (1 - 2*sigmoid(-2t)) for |t|<=12 (no overflow), else sign-preserving t.
    e = tl.exp(t)
    big = t > 12.0
    tanh_t = tl.tanh(tl.log1p(e))
    tanh_t = tl.where(big, 1.0, tanh_t)
    return t * tanh_t


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, N, S, BLOCK_S: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    base = x_ptr + pid_n * S
    # average of two consecutive positions 2*j, 2*j+1 after mish
    offs = 2 * (pid_s * BLOCK_S + tl.arange(0, BLOCK_S))
    mask = offs < S
    a = tl.load(base + offs, mask=mask, other=0.0)
    b = tl.load(base + offs + 1, mask=mask, other=0.0)
    res = (_mish(a) + _mish(b)) * 0.5
    ooffs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    tl.store(out_ptr + pid_n * (S // 2) + ooffs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, S = x.shape
        out = torch.empty((N, S // 2), dtype=x.dtype, device=x.device)
        BLOCK_S = 128
        grid = (N, triton.cdiv(S // 2, BLOCK_S))
        _mish_avgpool1d_kernel[grid](x, out, N, S, BLOCK_S=BLOCK_S)
        return out
