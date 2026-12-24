import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_gelu_kernel(
    x_ptr,
    y_ptr,
    n_out,          # total number of output elements (flat)
    OL,             # output last-dim size = L // 2
    C,              # channels
    L,              # input last-dim size
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_out

    # Decompose flat output index into (n, c, o)
    o = offs % OL
    rem = offs // OL
    c = rem % C
    n = rem // C

    in_base = (n * C + c) * L
    a0 = in_base + 2 * o
    a1 = in_base + 2 * o + 1

    v0 = tl.load(x_ptr + a0, mask=mask)
    v1 = tl.load(x_ptr + a1, mask=mask)
    avg = (v0 + v1) * 0.5

    # GELU tanh approximation (matches nn.GELU execution on this accelerator):
    #   0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # tl.tanh unavailable -> tanh(z) = 1 - 2 / (exp(2z) + 1), numerically safe.
    _c0 = 0.7978845608028654
    _c1 = 0.044715
    x3 = avg * avg * avg
    inner = _c0 * (avg + _c1 * x3)
    e = tl.exp(2.0 * inner)
    th = 1.0 - 2.0 / (e + 1.0)
    gelu = 0.5 * avg * (1.0 + th)

    tl.store(y_ptr + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, L = x.shape
        OL = L // 2
        n_out = N * C * OL
        y = torch.empty((N, C, OL), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_out, BLOCK_SIZE),)
        _avgpool1d_gelu_kernel[grid](
            x, y,
            n_out,
            OL, C, L,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
