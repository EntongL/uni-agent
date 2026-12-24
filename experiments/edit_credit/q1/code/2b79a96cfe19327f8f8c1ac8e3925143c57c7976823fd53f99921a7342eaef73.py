import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_diag_kernel(
    Xp,                 # pointer to input x, shape (B, input_size) contiguous
    Op,                 # pointer to output, shape (half, half)
    input_size_i32,     # full input feature width (even), e.g. 128
    half_i32,           # input_size // 2, e.g. 64
    HALF_BLOCK: tl.constexpr,   # tile along output rows/cols (== half when single program)
):
    # single program covers the whole (half, half) diagonal output matrix.
    offs_m = tl.arange(0, HALF_BLOCK)   # output row index == glu index i
    offs_n = tl.arange(0, HALF_BLOCK)   # output col index j

    # row mask: only valid i < half (HALF_BLOCK may equal half)
    row_mask = offs_m < half_i32
    col_mask = offs_n < half_i32

    # GLU: g[i] = x[0, i] * sigmoid(x[0, i + half])
    # x base for batch 0, feature i  -> Xp + 0*input_size + i
    xa = tl.load(Xp + offs_m, mask=row_mask, other=0.0)
    xb = tl.load(Xp + half_i32 + offs_m, mask=row_mask, other=0.0)
    g = xa * tl.sigmoid(xb)             # shape (HALF_BLOCK,)

    # out[i, j] = g[i] if i == j else 0
    i2 = offs_m[:, None]
    j2 = offs_n[None, :]
    diag = (i2 == j2) & (row_mask[:, None]) & (col_mask[None, :])
    val = tl.where(diag, g[:, None], 0.0)

    optr = Op + i2 * half_i32 + j2
    tl.store(optr, val, mask=(row_mask[:, None]) & (col_mask[None, :]))


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.input_size = input_size
        self.dim = dim
        self._half = input_size // 2

    def forward(self, x):
        # x shape (B, input_size); reference assumes batch 1 and takes x[0] diag.
        # Replicate reference semantics exactly with a Triton kernel.
        xc = x.contiguous()
        B = xc.shape[0]
        half = self._half
        out = torch.empty((half, half), dtype=xc.dtype, device=xc.device)

        # HALF_BLOCK is a power-of-two constexpr >= half; masks bound to half.
        HALF_BLOCK = triton.next_power_of_2(half)
        _glu_diag_kernel[(1,)](
            xc, out,
            xc.shape[1], half,
            HALF_BLOCK=HALF_BLOCK,
        )
        return out
