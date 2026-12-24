import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_isinf_kernel(X, OUT,
                      row_stride,        # stride between rows (elements in inner pre-split dim offset basis)
                      M, C,              # M rows, C half-width (last dim = 2*C)
                      BLOCK_M: tl.constexpr,
                      BLOCK_C: tl.constexpr):
    row0 = tl.program_id(0) * BLOCK_M
    cb0 = tl.program_id(1) * BLOCK_C

    r_off = row0 + tl.arange(0, BLOCK_M)
    c_off = cb0 + tl.arange(0, BLOCK_C)

    base = X + r_off[:, None] * row_stride
    x1 = tl.load(base + c_off[None, :])            # first half
    x2 = tl.load(base + c_off[None, :] + C)         # second half

    y = x1 * tl.sigmoid(x2)
    isinf_y = tl.math.isinf(y)

    obase = OUT + r_off[:, None] * C + c_off[None, :]
    tl.store(obase, isinf_y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x shape: (..., 2*C)
        x = x.contiguous()
        shape = x.shape
        C = shape[-1] // 2
        # flatten leading dims into rows M
        M = x.numel() // (2 * C)
        x2d = x.view(M, 2 * C)
        out = torch.empty((M, C), device=x.device, dtype=torch.bool)

        BLOCK_M = 16
        BLOCK_C = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(C, BLOCK_C))
        _glu_isinf_kernel[grid](x2d, out, x2d.stride(0), M, C,
                                BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C)
        # reshape to original leading dims + C
        out_shape = shape[:-1] + (C,)
        return out.view(out_shape)
