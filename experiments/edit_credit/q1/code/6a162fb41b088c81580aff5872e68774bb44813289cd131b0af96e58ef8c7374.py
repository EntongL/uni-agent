import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    x_ptr, out_ptr,
    H, W,
    H_in, W_in,
    pl, pr, pt, pb,
    divisor,
    BLOCK_SIZE: tl.constexpr,
):
    # Grid: (batch*C, cdiv(H, BLOCK_SIZE), cdiv(W, BLOCK_SIZE))
    c = tl.program_id(0)
    ph = tl.program_id(1)
    pw = tl.program_id(2)

    bh = ph * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    bw = pw * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    h_in = bh - pt
    w_in = bw - pl

    valid = (bh[:, None] < H) & (bw[None, :] < W)
    valid = valid & (h_in[:, None] >= 0) & (h_in[:, None] < H_in)
    valid = valid & (w_in[None, :] >= 0) & (w_in[None, :] < W_in)

    # input layout: [batch, C, H_in, W_in] contiguous
    in_off = c * H_in * W_in + h_in[:, None] * W_in + w_in[None, :]
    val = tl.load(x_ptr + in_off, mask=valid, other=0.0)

    # torch.round semantics: half-to-even on (val / divisor)
    y = val / divisor
    fy = tl.floor(y)
    frac = y - fy
    near_half = tl.abs(frac - 0.5) < 1e-9
    fy_int = fy.to(tl.int32)
    odd = (fy_int % 2) != 0
    r = tl.where(near_half & odd, fy + 1.0, fy)
    r = tl.where((frac >= 0.5) & ~near_half, fy + 1.0, r)
    out_val = r * divisor

    # output layout: [batch, C, H, W] contiguous
    out_off = c * H * W + bh[:, None] * W + bw[None, :]
    tl.store(out_ptr + out_off, out_val, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = tuple(pad_width)
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        pl, pr, pt, pb = self.pad_width
        batch, C, H_in, W_in = x.shape
        H = H_in + pt + pb
        W = W_in + pl + pr

        x = x.contiguous()
        out = torch.empty((batch, C, H, W), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 16
        grid = (batch * C, triton.cdiv(H, BLOCK_SIZE), triton.cdiv(W, BLOCK_SIZE))
        _pad_round_kernel[grid](
            x, out,
            H, W,
            H_in, W_in,
            pl, pr, pt, pb,
            self.rounding_divisor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
