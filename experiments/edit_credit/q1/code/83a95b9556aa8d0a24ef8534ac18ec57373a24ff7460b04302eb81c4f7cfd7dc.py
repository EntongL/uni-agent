import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_normalize_kernel(x_ptr, out_ptr, N, H, W, BLOCK_HW: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is (N, H, W) after squeeze. F.normalize(x, p=2, dim=0) normalizes
    # along dim 0 (size N) for each (h, w) column.
    # Grid: 256 programs, each handles a tile of HW positions.
    npg = tl.num_programs(0)
    pid = tl.program_id(0)
    hw_total = H * W
    for hw_start in range(pid * BLOCK_HW, hw_total, npg * BLOCK_HW):
        offs_hw = hw_start + tl.arange(0, BLOCK_HW)
        mask_hw = offs_hw < hw_total
        h = offs_hw // W
        w = offs_hw % W
        # Load the N-element column with a power-of-2 block and mask
        n_offs = tl.arange(0, BLOCK_N)
        mask_n = n_offs < N
        # x layout: (N, H, W), x[n, h, w] at offset n*H*W + h*W + w
        # col shape: (BLOCK_N, BLOCK_HW)
        col = tl.load(x_ptr + n_offs[:, None] * H * W + h[None, :] * W + w[None, :],
                      mask=mask_n[:, None] & mask_hw[None, :], other=0.0)
        norm = tl.sqrt(tl.sum(col * col, axis=0))
        tl.store(out_ptr + n_offs[:, None] * H * W + h[None, :] * W + w[None, :],
                 col / norm, mask=mask_n[:, None] & mask_hw[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x shape: (16, 1, 32, 32) -> squeeze -> (16, 32, 32)
        N, _, H, W = x.shape
        x_sq = torch.squeeze(x)
        out = torch.empty((N, H, W), dtype=x.dtype, device=x.device)
        BLOCK_HW = 32
        BLOCK_N = 32  # power of 2 >= N=16
        grid = (256,)
        _squeeze_normalize_kernel[grid](x_sq, out, N, H, W, BLOCK_HW=BLOCK_HW, BLOCK_N=BLOCK_N)
        return out
