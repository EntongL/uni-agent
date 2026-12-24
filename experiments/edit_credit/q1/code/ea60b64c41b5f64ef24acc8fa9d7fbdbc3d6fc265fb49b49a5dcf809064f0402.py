import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_square_kernel(x_ptr, out_ptr, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # each program handles one (b, c) plane of size H x W
    pid = tl.program_id(0)
    # x layout: [B, C, H, W]; pid indexes b*C + c
    # plane base
    base = x_ptr + pid * H * W
    total = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype)
    for h in range(0, H, BLOCK_H):
        for w in range(0, W, BLOCK_W):
            offs = (h + tl.arange(0, BLOCK_H)) * W + (w + tl.arange(0, BLOCK_W))
            total += tl.load(base + offs)
    mean_val = tl.sum(total) / (H * W)
    out_ptr[pid] = mean_val * mean_val


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()

    def forward(self, x):
        x = x.cuda()
        B, C, H, W = x.shape
        out = torch.empty((B, C, 1, 1), dtype=x.dtype, device=x.device)
        BLOCK_H = 64
        BLOCK_W = 64
        _pool_square_kernel[(B * C,)](x, out.reshape(B, C), H, W, BLOCK_H, BLOCK_W)
        return out
