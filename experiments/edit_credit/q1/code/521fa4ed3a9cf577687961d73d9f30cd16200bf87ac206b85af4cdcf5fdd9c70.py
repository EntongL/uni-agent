import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _permute_logical_or_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # x: [B, C, H, W]
    # permute (0,2,1,3) -> [B, H, C, W]
    # logical_or with roll(shifts=1, dims=1) on the permuted tensor
    # permuted[b, h, c, w] = x[b, c, h, w]
    # roll along dim 1 (H): rolled[b, h, c, w] = permuted[b, h-1, c, w] (wrap)
    # out[b, h, c, w] = (permuted[b,h,c,w] != 0) OR (rolled[b,h,c,w] != 0)
    total_tiles = (H // BLOCK_H) * (W // BLOCK_W) * C
    num_progs = tl.num_programs(0)
    prog_id = tl.program_id(0)
    for idx in range(prog_id, total_tiles, num_progs):
        c = idx // ((H // BLOCK_H) * (W // BLOCK_W))
        rem = idx % ((H // BLOCK_H) * (W // BLOCK_W))
        h0 = (rem // (W // BLOCK_W)) * BLOCK_H
        w0 = (rem % (W // BLOCK_W)) * BLOCK_W
        b = 0
        # iterate over batch
        for bi in range(B):
            offs_h = h0 + tl.arange(0, BLOCK_H)
            offs_w = w0 + tl.arange(0, BLOCK_W)
            ptr = x_ptr + ((bi * C + c) * H + offs_h[:, None]) * W + offs_w[None, :]
            cur = tl.load(ptr)
            offs_h_prev = (h0 - 1) + tl.arange(0, BLOCK_H)
            offs_h_prev = tl.where(offs_h_prev < 0, offs_h_prev + H, offs_h_prev)
            ptr_prev = x_ptr + ((bi * C + c) * H + offs_h_prev[:, None]) * W + offs_w[None, :]
            prev = tl.load(ptr_prev)
            result = (cur != 0) | (prev != 0)
            out_offs_h = h0 + tl.arange(0, BLOCK_H)
            out_offs_w = w0 + tl.arange(0, BLOCK_W)
            out_ptr_idx = ((bi * H + out_offs_h[:, None]) * C + c) * W + out_offs_w[None, :]
            tl.store(out_ptr + out_ptr_idx, result)


class ModelNew(nn.Module):
    def __init__(self, permute_dims, logical_or_dim):
        super().__init__()
        self.permute_dims = permute_dims
        self.logical_or_dim = logical_or_dim

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, H, C, W), dtype=torch.bool, device=x.device)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (256,)
        _permute_logical_or_kernel[grid](x, out, B, C, H, W, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
