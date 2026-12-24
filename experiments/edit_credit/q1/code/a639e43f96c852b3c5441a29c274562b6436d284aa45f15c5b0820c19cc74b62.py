import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr,
                           S, O, B, M,
                           BLK: tl.constexpr):
    pid = tl.program_id(0)

    # Each program handles a strided set of output row-col elements.
    # Linear index j in [0, M); row = j // O, col = j % O.
    base_j = pid * BLK
    offs = tl.arange(0, BLK)
    msk = offs < M
    j = base_j + offs

    row = j // O
    col = j % O
    in_col = 2 * col + tl.arange(0, 2)

    # gather input vector: [BLK, 2]
    in_mask = msk[:, None]
    xv = tl.load(x_ptr + row[:, None] * S + in_col[None, :], mask=in_mask, other=0.0)

    # mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    sp = tl.log(1.0 + tl.exp(xv))
    t = tl.math.tanh(sp)
    mh = xv * t

    # avg_pool1d kernel=2 stride=2 -> average the two loaded values
    res = tl.sum(mh, axis=1) * 0.5

    tl.store(out_ptr + row * O + col, res, mask=msk)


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
        _mish_avgpool1d_kernel[grid](x, out, S, O, B, M, BLK=BLK)
        return out
