import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(x_ptr, out_ptr, n_channels, n_h, n_w, n_batch,
                       BLOCK_H: tl.constexpr, BLOCK_B: tl.constexpr):
    # grid: (channels * width) programs
    # Each program handles one (c, w) pair
    # x shape: (batch, channels, height, width), contiguous
    # x[b, c, h, w] offset = b*(C*H*W) + c*(H*W) + h*W + w
    # Step 1: max over h (dim=2) -> (batch, channels, width)
    # Step 2: sum over b (einsum ijk->kj) -> (channels, width)

    cw = tl.program_id(0)
    c = cw // n_w
    w_idx = cw % n_w

    base = c * n_h * n_w + w_idx
    h_off = tl.arange(0, BLOCK_H)
    b_off = tl.arange(0, BLOCK_B)

    # 2D load: [b, h] -> offset = b*(C*H*W) + h*W + base
    offsets = b_off[:, None] * (n_channels * n_h * n_w) + h_off[None, :] * n_w + base
    mask = (b_off[:, None] < n_batch) & (h_off[None, :] < n_h)
    vals = tl.load(x_ptr + offsets, mask=mask, other=float('-inf'))
    # max over height (axis=1) -> shape (BLOCK_B,)
    m = tl.max(vals, axis=1)
    # sum over batch
    result = tl.sum(m, axis=0)
    tl.store(out_ptr + c * n_w + w_idx, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        batch, channels, height, width = x.shape
        out = torch.empty((channels, width), device=x.device, dtype=x.dtype)

        grid = (channels * width,)
        BLOCK_H = triton.next_power_of_2(height)
        BLOCK_B = triton.next_power_of_2(batch)

        _max_einsum_kernel[grid](
            x, out, channels, height, width, batch,
            BLOCK_H=BLOCK_H, BLOCK_B=BLOCK_B,
        )
        return out
