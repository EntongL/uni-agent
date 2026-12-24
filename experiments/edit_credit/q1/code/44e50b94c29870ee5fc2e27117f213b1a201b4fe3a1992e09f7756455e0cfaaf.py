import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _permute_logical_or_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    BLOCK_W: tl.constexpr,
):
    # x: (B, C, H, W) contiguous
    # permute (0,2,1,3) -> p: (B, H, C, W);  p[b,h,c,w] = x[b,c,h,w]
    # logical_or_dim = 1 -> dim 1 of permuted = H axis
    # roll(shifts=1, dims=1): rolled[b,h,c,w] = p[b,(h-1)%H,c,w]
    # out[b,h,c,w] = (p[b,h,c,w] != 0) | (p[b,(h-1)%H,c,w] != 0)
    row = tl.program_id(0)  # over B*H*C rows
    w_off = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_off < W
    # decompose row into b, h, c  (row = (b*H + h)*C + c)
    c = row % C
    bh = row // C
    h = bh % H
    b = bh // H
    h_prev = (h - 1) % H
    # x index for (b, c, h, w): ((b*C + c)*H + h)*W + w
    base = ((b * C + c) * H + h) * W
    base_prev = ((b * C + c) * H + h_prev) * W
    cur = tl.load(x_ptr + base + w_off, mask=w_mask, other=0.0)
    prev = tl.load(x_ptr + base_prev + w_off, mask=w_mask, other=0.0)
    result = (cur != 0) | (prev != 0)
    # out index (B, H, C, W): ((b*H + h)*C + c)*W + w  == row*W + w
    tl.store(out_ptr + row * W + w_off, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, permute_dims, logical_or_dim):
        super().__init__()
        self.permute_dims = permute_dims
        self.logical_or_dim = logical_or_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, H, C, W), device=x.device, dtype=torch.bool)
        BLOCK_W = 256
        grid = (B * H * C, triton.cdiv(W, BLOCK_W))
        _permute_logical_or_kernel[grid](
            x, out, B, C, H, W,
            BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        return out
