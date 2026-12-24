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
    x0 = pid * BLOCK
    out_row = x0 + offs
    r_ok = (out_row < H_out)

    # source row in input; out_row in [top, top+H_in) -> in_row in [0, H_in)
    in_row = out_row - top
    src_row_ok = (in_row >= 0) & (in_row < H_in)

    base = X + (N * C * H_in * W_in)
    ybase = Y + (N * C * H_out * W_out)

    for cb in tl.range(0, W_out, BLOCK):
        col_off = cb + offs
        in_col = col_off - left
        c_ok = (col_off < W_out) & (in_col >= 0) & (in_col < W_in)
        mask = r_ok[:, None] & src_row_ok[:, None] & c_ok[None, :]
        ptr = base + in_row[:, None] * W_in + in_col[None, :]
        v = tl.load(ptr, mask=mask, other=0.0)
        s = tl.where(v > 0, 1.0, tl.where(v < 0, -1.0, 0.0))
        yptr = ybase + out_row[:, None] * W_out + col_off[None, :]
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

        BLOCK = 64
        grid = (triton.cdiv(H_out, BLOCK), C, N)
        _pad_sign_kernel[grid](
            x, y,
            H_in, W_in, H_out, W_out,
            pad_top, pad_left,
            BLOCK=BLOCK,
        )
        return y
