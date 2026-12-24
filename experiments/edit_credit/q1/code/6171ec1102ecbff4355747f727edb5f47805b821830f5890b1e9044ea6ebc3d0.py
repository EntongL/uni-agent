import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(X, Y,
                     H_in, W_in, H_out, W_out,
                     top, left,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    C = tl.program_id(1)
    N = tl.program_id(2)

    offs = tl.arange(0, BLOCK)

    out_row = pid * BLOCK + offs
    r_ok = out_row < H_out
    in_row = out_row - top
    src_row_ok = (in_row >= 0) & (in_row < H_in)
    row_ok = r_ok & src_row_ok
    rmask = row_ok[:, None]

    xb = X + (N * C * H_in * W_in)
    yb = Y + (N * C * H_out * W_out)

    for cb in tl.range(0, W_out, BLOCK):
        col_off = cb + offs
        in_col = col_off - left
        col_ok = (col_off < W_out) & (in_col >= 0) & (in_col < W_in)
        cmask = col_ok[None, :]

        mask = rmask & cmask

        # 2D gather of the raw (zero-padded) values
        xptr = xb + in_row * W_in + in_col
        v = tl.load(xptr, mask=mask, other=0.0)

        # compute sign on a flat 1D tile via 2D->1D index decomposition
        out = tl.arange(0, BLOCK * BLOCK)
        r2 = out // BLOCK
        c2 = out - r2 * BLOCK
        v1 = tl.reshape(v, (BLOCK * BLOCK,))
        s1 = tl.where(v1 > 0, 1.0, tl.where(v1 < 0, -1.0, 0.0))
        m2 = rmask * cmask
        s = tl.sum(m2 * s1, axis=0)

        yptr = yb + out_row * W_out + col_off
        tl.store(yptr, s.to(yptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = tuple(int(v) for v in value)

    def forward(self, x):
        pad_top, pad_bottom, pad_left, pad_right = self.value
        N, C, H_in, W_in = x.shape
        H_out = H_in + pad_top + pad_bottom
        W_out = W_in + pad_left + pad_right
        x = x.contiguous()
        y = torch.empty((N, C, H_out, W_out), dtype=x.dtype, device=x.device)

        BLOCK = 32
        grid = (triton.cdiv(H_out, BLOCK), C, N)
        _pad_sign_kernel[grid](
            x, y,
            H_in, W_in, H_out, W_out,
            pad_top, pad_left,
            BLOCK=BLOCK,
        )
        return y
