import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(
    x_ptr, out_ptr,
    N, H, W, C,
    BLOCK: tl.constexpr,
):
    # x: (N, C, H, W) uint8, contiguous
    # out: in-place result in the permuted layout (N, H, W, C)
    #   out strides = (H*W, 1, W, C)
    # result[n, h, w, c] = x[n, c, h, w] ^ x[n, c, (h-1)%H, w]
    pid = tl.program_id(0)
    w_tiles = tl.cdiv(W, BLOCK)
    row = pid // w_tiles
    w_tile = pid % w_tiles
    n = row // H
    h = row % H

    w_off = w_tile * BLOCK + tl.arange(0, BLOCK)
    w_mask = w_off < W

    hp = h - 1
    if hp < 0:
        hp = H - 1

    c_idx = tl.arange(0, BLOCK)
    c_mask = c_idx < C
    # x offset for (n, c, h, w): n*(C*H*W) + c*(H*W) + h*W + w
    cur = tl.load(
        x_ptr + n * (C * H * W) + c_idx[None, :] * (H * W) + h * W + w_off[:, None],
        mask=w_mask[:, None] & c_mask[None, :],
        other=0,
    )
    prev = tl.load(
        x_ptr + n * (C * H * W) + c_idx[None, :] * (H * W) + hp * W + w_off[:, None],
        mask=w_mask[:, None] & c_mask[None, :],
        other=0,
    )
    res = cur ^ prev
    # out offset for (n, h, w, c): n*(H*W) + h*W + w*C + c
    tl.store(
        out_ptr + n * (H * W) + h * W + w_off[:, None] * C + c_idx[None, :],
        res,
        mask=w_mask[:, None] & c_mask[None, :],
    )


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.permute(x, (0, 2, 3, 1))  # non-contiguous view, strides (H*W,1,W,C)
        BLOCK = 128
        w_tiles = (W + BLOCK - 1) // BLOCK
        grid = (N * H * w_tiles,)
        _permute_xor_kernel[grid](x, out, N, H, W, C, BLOCK=BLOCK)
        return out
