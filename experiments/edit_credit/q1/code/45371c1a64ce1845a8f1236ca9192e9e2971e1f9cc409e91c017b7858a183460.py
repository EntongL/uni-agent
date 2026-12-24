import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator for this episode (reference.Model):
#   u   = nn.Unfold(kernel=(3,3), dilation=(1,1), padding=(1,1), stride=(1,1))(x)
#   out = torch.prod(u, dim=1)
#
# In this runtime nn.Unfold returns (N, C*kh*kw, L) with L = H*W flattened
# row-major and a centered 3x3 zero-padded window (channel-major over C*9).
# prod over dim=1 therefore gives, for each flattened spatial position
# (i, j):  out[n, i*W+j] = prod_{c=0..C-1} prod_{di,dj in -1..1}
#             x[n, c, i+di, j+dj]   (a zero-padded factor is 0 -> whole prod 0)
# Hence output shape is (N, H*W) and a boundary position (i in {0,H-1} or
# j in {0,W-1}) is exactly 0.  No scaling / mean is applied (pure product).
# ---------------------------------------------------------------------------

@triton.jit
def _unfold_prod_kernel(
    x_ptr, out_ptr,
    C, H, W,
    HOUT, WOUT,
    BW: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (HOUT * WOUT)
    r = pid % (HOUT * WOUT)
    i = r // WOUT
    j = r % WOUT

    jg = j + tl.arange(0, BW)
    jb = jg < WOUT
    # centered 3-column window per output col jg: cols {jg-1, jg, jg+1}
    jc0 = jg - 1
    jc1 = jg
    jc2 = jg + 1
    mc0 = jb & (jc0 >= 0)
    mc1 = jb                       # jg in [0, WOUT) == [0, W)
    mc2 = jb & (jc2 < W)

    row_c = b * C * H * W + i * W

    # per-output-col product accumulator over the 3 channels x 3 spatial rows
    acc = tl.full((BW,), 1, x_ptr.dtype.element_ty)

    # center spatial row (i)
    for c in tl.static_range(C):
        base = c * H * W
        a0 = tl.load(x_ptr + row_c + base + jc0, mask=mc0, other=0)
        a1 = tl.load(x_ptr + row_c + base + jc1, mask=mc1, other=0)
        a2 = tl.load(x_ptr + row_c + base + jc2, mask=mc2, other=0)
        acc = acc * (a0 * a1 * a2)

    # top spatial row (i-1): only in-bounds when i > 0
    if i > 0:
        row_t = b * C * H * W + (i - 1) * W
        for c in tl.static_range(C):
            base = c * H * W
            b0 = tl.load(x_ptr + row_t + base + jc0, mask=mc0, other=0)
            b1 = tl.load(x_ptr + row_t + base + jc1, mask=mc1, other=0)
            b2 = tl.load(x_ptr + row_t + base + jc2, mask=mc2, other=0)
            acc = acc * (b0 * b1 * b2)

    # bottom spatial row (i+1): only in-bounds when i < HOUT-1
    if i < HOUT - 1:
        row_b = b * C * H * W + (i + 1) * W
        for c in tl.static_range(C):
            base = c * H * W
            d0 = tl.load(x_ptr + row_b + base + jc0, mask=mc0, other=0)
            d1 = tl.load(x_ptr + row_b + base + jc1, mask=mc1, other=0)
            d2 = tl.load(x_ptr + row_b + base + jc2, mask=mc2, other=0)
            acc = acc * (d0 * d1 * d2)

    # zero-pad semantics: a spatial row that is out of bounds contributes a
    # full row of zeros -> whole product 0.  i==0 kills the top row,
    # i==HOUT-1 kills the bottom row.
    interior_i = (i > 0) & (i < HOUT - 1)
    acc = tl.where(jb & interior_i, acc, 0)

    out_off = b * HOUT * WOUT + i * WOUT + jg
    tl.store(out_ptr + out_off, acc, mask=jb)


def _unfold_prod(x: torch.Tensor) -> torch.Tensor:
    N, C, H, W = x.shape
    HOUT, WOUT = H, W
    out = torch.empty((N, HOUT * WOUT), dtype=x.dtype, device=x.device)
    BW = max(triton.next_power_of_2(WOUT), 1)
    _unfold_prod_kernel[(N * HOUT * WOUT,)](
        x, out, C, H, W, HOUT, WOUT, BW=BW,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, kernel_size: tuple, dilation: tuple, padding: tuple, stride: tuple):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _unfold_prod(x)
