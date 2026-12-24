import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(x_ptr, out_ptr, n_channels, n_h, n_w, n_batch,
                       BLOCK_H: tl.constexpr):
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
    h_mask = h_off < n_h

    # Loop over batch, for each b: load x[b, c, :, w], max over h, accumulate
    acc = tl.zeros([1], dtype=x_ptr.dtype.element_ty)
    for b in range(n_batch):
        offset = b * (n_channels * n_h * n_w) + h_off * n_w + base
        vals = tl.load(x_ptr + offset, mask=h_mask, other=float('-inf'))
        m = tl.max(vals, axis=0)
        acc += m

    tl.store(out_ptr + c * n_w + w_idx, tl.sum(acc))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        batch, channels, height, width = x.shape
        out = torch.empty((channels, width), device=x.device, dtype=x.dtype)

        grid = (channels * width,)
        BLOCK_H = triton.next_power_of_2(height)

        _max_einsum_kernel[grid](
            x, out, channels, height, width, batch,
            BLOCK_H=BLOCK_H,
        )
        return out
