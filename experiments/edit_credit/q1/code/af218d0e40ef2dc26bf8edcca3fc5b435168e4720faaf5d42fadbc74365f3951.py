import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(
    x_ptr, out_ptr,
    N, H, W,
    BLOCK: tl.constexpr,
):
    # x: (N, C, H, W) uint8
    # out: (N, H, W, C) = permute(x, (0,2,3,1))
    # result[n, h, w, c] = out[n,h,w,c] ^ out[n,h-1,w,c]  (roll shift=1 along dim=1, wrap)
    pid = tl.program_id(0)
    # each program handles a tile of W along the last dim for a fixed (n, h)
    # total rows = N * H
    rows = N * H
    # grid over rows * (W / BLOCK)
    w_tiles = tl.cdiv(W, BLOCK)
    row = pid // w_tiles
    w_tile = pid % w_tiles
    n = row // H
    h = row % H

    w_off = w_tile * BLOCK + tl.arange(0, BLOCK)
    w_mask = w_off < W

    c = tl.arange(0, BLOCK)  # C is small; use BLOCK for c too but mask
    # Actually C=3, load per channel
    # out[n, h, w, c] = x[n, c, h, w]
    # prev h: hp = (h - 1) % H
    hp = h - 1
    if hp < 0:
        hp = H - 1

    c_idx = tl.arange(0, 4)
    c_mask = c_idx < 4  # C=3
    # load current row values for all c: shape (C, BLOCK)
    cur = tl.load(
        x_ptr + (n * 4 + c_idx)[:, None] * (H * W) + h * W + w_off[None, :],
        mask=c_mask[:, None] & w_mask[None, :],
        other=0,
    )
    prev = tl.load(
        x_ptr + (n * 4 + c_idx)[:, None] * (H * W) + hp * W + w_off[None, :],
        mask=c_mask[:, None] & w_mask[None, :],
        other=0,
    )
    res = tl.bitwise_xor(cur, prev)
    # store to out[n, h, w, c]: out shape (N, H, W, C)
    tl.store(
        out_ptr + ((n * H + h) * W + w_off)[:, None] * 4 + c_idx[None, :],
        tl.trans(res),
        mask=w_mask[:, None] & c_mask[None, :],
    )


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, H, W, C), dtype=x.dtype, device=x.device)
        BLOCK = 128
        w_tiles = (W + BLOCK - 1) // BLOCK
        grid = (N * H * w_tiles,)
        _permute_xor_kernel[grid](x, out, N, H, W, BLOCK=BLOCK)
        return out
