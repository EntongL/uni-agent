import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish(x):
    # mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    sp = tl.log(1.0 + tl.exp(x))
    return x * tl.math.tanh(sp)


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, S, O, M, BLK: tl.constexpr):
    pid = tl.program_id(0)

    # Each program handles a strided set of output row-col elements.
    # Linear index j in [0, M); row = j // O, col = j % O.
    offs = tl.arange(0, BLK)
    msk = offs < M
    j = pid * BLK + offs

    row = j // O
    col = j % O

    # two input columns for this output element
    p0 = row * S + 2 * col
    p1 = p0 + 1
    in_mask = msk

    a = tl.load(x_ptr + p0, mask=in_mask, other=0.0)
    b = tl.load(x_ptr + p1, mask=in_mask, other=0.0)

    # mish on each, then avg_pool1d kernel=2 stride=2 -> average
    res = (_mish(a) + _mish(b)) * 0.5

    tl.store(out_ptr + j, res, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, S = x.shape
        O = S // 2
        M = B * O
        out = torch.empty((B, O), device=x.device, dtype=x.dtype)

        BLK = 256
        grid = ((M + BLK - 1) // BLK,)
        _mish_avgpool1d_kernel[grid](x, out, S, O, M, BLK=BLK)
        return out
