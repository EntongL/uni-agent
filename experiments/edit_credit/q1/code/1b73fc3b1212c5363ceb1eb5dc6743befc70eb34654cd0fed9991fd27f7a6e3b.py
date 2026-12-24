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
    in_row = out_row - top
    r_ok = (out_row < H_out) & (in_row >= 0) & (in_row < H_in)

    xb = X + (N * C * H_in * W_in)
    yb = Y + (N * C * H_out * W_out)

    # flat row-block of output elements for this program (1D)
    rblock = (pid * BLOCK + offs) * W_out
    rblk_ok = rblock < (N * C * H_out * W_out)

    for cb in tl.range(0, W_out, BLOCK):
        col_off = cb + offs
        in_col = col_off - left
        c_ok = (col_off < W_out) & (in_col >= 0) & (in_col < W_in)

        # standard 2D load/store index idiom (no explicit broadcast reshape)
        mask = r_ok[:, None] & c_ok[None, :]
        xptr = xb + in_row[:, None] * W_in + in_col[None, :]
        v = tl.load(xptr, mask=mask, other=0.0)

        # sign on a flat 1D tile via pure 1D arithmetic, then recombine by 2D mask
        colb = cb + offs
        out_flat = rblock[:, None] + colb[None, :]
        in_flat = (in_row[:, None] * W_in + in_col[None, :]) + (N * C * H_in * W_in)
        ok = out_flat < (N * C * H_out * W_out) & (in_flat >= 0) & (in_flat < (N * C + 1) * H_in * W_in)
        vf = tl.load(X + in_flat, mask=ok, other=0.0)
        s1 = tl.where(vf > 0, 1.0, tl.where(vf < 0, -1.0, 0.0))
        s = tl.where(mask, s1, 0.0)

        yptr = yb + out_row[:, None] * W_out + col_off[None, :]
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
