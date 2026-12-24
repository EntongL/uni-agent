import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Y, R, C, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * C
    ybase = Y + row * C

    offs = tl.arange(0, BLOCK_C)
    mask = offs < C

    x = tl.load(base + offs, mask=mask, other=float('-inf')).to(tl.float32)

    # ---- log-softmax over dim=1 (features / columns), computed in fp32 ----
    xmax = tl.max(x, 0)
    exp = tl.exp(x - xmax)
    sumexp = tl.sum(exp, 0)
    logsumexp = xmax + tl.log(sumexp)

    lsm = x - logsumexp

    # ---- GELU (default 'none' approximation), computed in fp32 ----
    sqrt_half = 0.70710678118654752440
    erf = tl.erf(lsm * sqrt_half)
    out = 0.5 * lsm * (1.0 + erf)

    # ---- round fp32 -> bf16 with round-to-nearest-even, then emit as bf16 ----
    # This yields the closest bf16 to the exact value (max error <= 0.5 ulp),
    # independent of the backend's tensor->scalar cast behaviour.
    f = out.to(tl.int32, bitcast=True)
    rne = (f + 0x7FFF + ((f >> 16) & 1)) & 0xFFFF0000
    b16 = (rne >> 16).to(tl.uint16)
    b16 = b16.to(tl.bfloat16, bitcast=True)

    tl.store(ybase + offs, b16, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 2:
            R, C = x.shape
        else:
            R = x.shape[0]
            C = x.numel() // R
        y = torch.empty_like(x)

        BLOCK_C = triton.next_power_of_2(C)
        _logsoftmax_gelu_kernel[(R,)](x, y, R, C, BLOCK_C=BLOCK_C)

        return y.reshape(shape)
