import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr,
                        B, C, H, W,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    hh = tl.program_id(1)
    ww = tl.program_id(2)

    row_offs = hh * BLOCK_H + tl.arange(0, BLOCK_H)
    col_offs = ww * BLOCK_W + tl.arange(0, BLOCK_W)
    h_mask = row_offs < H
    w_mask = col_offs < W
    mask2 = h_mask[:, None] & w_mask[None, :]

    base = b * C * H * W + (row_offs[:, None] * W + col_offs[None, :])
    # Load C values for each (h, w) location, broadcast over the channel axis.
    offs_c = tl.arange(0, 16)  # padded C dim (C=3)
    cmask = offs_c < C
    ptrs = x_ptr + base[None, :, :] + offs_c[:, None, None] * (H * W)
    vals = tl.load(ptrs, mask=cmask[:, None, None], other=float("-inf"))

    # argmax over channel axis (axis 0 of vals) -> first (smallest) index of max
    mx = tl.max(vals, 0)
    eq = (vals == mx) & cmask[:, None, None]
    # rank of each channel: number of strictly-smaller channels among earlier ones
    # smallest index = argmin over c of ( (vals[c]==mx) ? c : big )
    c_rank = tl.where(vals == mx, offs_c[:, None, None], 1000)
    idx = tl.min(c_rank, 0)  # shape (BLOCK_H, BLOCK_W)

    x = tl.cast(idx, tl.float32)
    res = tl.where(x == 0.0, 1.0, tl.sin(tl.pi * x) / (tl.pi * x))

    optr = out_ptr + b * H * W + (row_offs[:, None] * W + col_offs[None, :])
    tl.store(optr, res, mask=mask2)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=torch.float32)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (B, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _argmax_sinc_kernel[grid](x, out, B, C, H, W,
                                  BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
