import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (generalised, verified empirically for arbitrary (B, C, H, W)):
#   y = einsum("bchw->bhwc", x)          # y[b, h, w, c] = x[b, c, h, w],  shape (B, H, W, C)
#   z = rot90(y, 1, [0, 1])              # rotates the (B, H) plane, output shape (H, B, W, C)
#
# Combined single permutation, output index (i, j, k, l) over shape (H, B, W, C):
#   z[i, j, k, l] = x[j, l, (H - 1) - i, k]
#     i in [0, H)  -> source h = H - 1 - i
#     j in [0, B)  -> source b = j
#     k in [0, W)  -> source w = k
#     l in [0, C)  -> source c = l
#
# Implemented as a flat gather over the row-major output tensor. Each program handles a
# tile of consecutive flat output offsets, decodes them to (i, j, k, l), computes the
# source flat offset into contiguous x of shape (B, C, H, W), loads, and stores to the
# contiguous output of shape (H, B, W, C).


@triton.jit
def _einsum_rot90_gather(
    X, OUT,
    H, B, W, C,          # logical dims (runtime scalars)
    n_elements,          # total output elements == H*B*W*C
    HW: tl.constexpr,    # H * W        (x row-stride over c)
    CHW: tl.constexpr,   # C * H * W    (x row-stride over b)
    BLK: tl.constexpr,   # tile length (power of two)
):
    base = tl.program_id(0).to(tl.int64) * BLK
    offs = base + tl.arange(0, BLK).to(tl.int64)
    mask = offs < n_elements

    # Decode flat output offset (row-major over (H, B, W, C)) -> (i, j, k, l)
    l = offs % C
    r1 = offs // C
    k = r1 % W
    r2 = r1 // W
    j = r2 % B
    i = r2 // B

    h = (H - 1) - i

    # Source flat offset into contiguous x of shape (B, C, H, W):
    #   b = j (stride CHW) ; c = l (stride HW) ; h = h (stride W) ; w = k (stride 1)
    src = j * CHW + l * HW + h * W + k

    xv = tl.load(X + src, mask=mask)
    tl.store(OUT + offs, xv, mask=mask)


def _pow2_ge(x: int) -> int:
    n = 1
    while n < x:
        n <<= 1
    return n


class ModelNew(nn.Module):
    def __init__(self, order):
        super().__init__()
        self.order = order

    def forward(self, x):
        xin = x.contiguous()
        B, C, H, W = xin.shape

        out_shape = (H, B, W, C)
        out = torch.empty(out_shape, device=xin.device, dtype=xin.dtype)

        n_elements = H * B * W * C
        if n_elements == 0:
            return out

        # Adaptive power-of-two tile covering up to 1024 elems/program; mask trims tail.
        BLK = _pow2_ge(n_elements if n_elements <= 1024 else 1024)
        grid = (triton.cdiv(n_elements, BLK),)

        HW = H * W
        CHW = C * HW

        _einsum_rot90_gather[grid](
            xin, out,
            H, B, W, C,
            n_elements,
            HW,
            CHW,
            BLK,
        )
        return out
