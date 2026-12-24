import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_mul_kernel(
    x_ptr, m_ptr, out_ptr,
    N, H, W,
    B, C, A,
    BH, CH, AH,
    BW, CW, AW,
    BLOCK_SIZE: tl.constexpr,
):
    # x has shape (N, H, W) with strides (B, C, A)
    # out / m have shape (N, C, A) with strides (BH, CH, AW)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * A
    mask = offs < total

    n = offs // (C * A)
    rem = offs % (C * A)
    c = rem // A
    a = rem % A

    # out index (n, c, a) -> x index (n, a, c)
    x_idx = n * B + a * C + c * A
    out_idx = n * BH + c * CH + a * AW

    xv = tl.load(x_ptr + x_idx, mask=mask)
    mv = tl.load(m_ptr + out_idx, mask=mask)

    tl.store(out_ptr + out_idx, xv * mv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        N, H, W = x.shape
        C, A = W, H  # out shape (N, C, A) == (N, W, H)
        out = torch.empty((N, C, A), device=x.device, dtype=x.dtype)

        x = x.contiguous()
        B, Cx, Ax = x.stride()
        m = self.multiply_tensor.contiguous()
        BH, CH, AW = m.stride()

        total = N * C * A
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _transpose_mul_kernel[grid](
            x, m, out,
            N, H, W,
            B, Cx, Ax,
            BH, CH, AW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
