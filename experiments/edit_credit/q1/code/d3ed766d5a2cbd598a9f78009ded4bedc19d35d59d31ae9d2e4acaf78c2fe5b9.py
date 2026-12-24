import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(x_ptr, y_ptr, out_ptr,
                                 N, H, W,
                                 BLOCK: tl.constexpr):
    # Each program handles a tile of the (H, W) plane for one (n, c) slice.
    # Grid is (N*H*W / BLOCK,). We loop with tl.num_programs(0) style tiling.
    pid = tl.program_id(0)
    # Total number of elements in the H*W plane
    # We process BLOCK elements at a time across the whole tensor
    # Total elements = N * C * H * W, but C is fixed at 3
    # Let's just linearize over the entire tensor
    # Actually, let's tile over the last two dims (H, W) for each (n, c)
    # Total programs needed: N * C * H * W / BLOCK
    # But we launch a fixed grid and loop.

    # Simpler approach: linearize the entire output tensor
    # out[n, c, h, w] = relu(y[n, c, h, w] + w)
    # where w is the column index (0..W-1)
    # The grid_x addition is on x but x is not used in the final output!
    # out = x + grid_x  -> temp
    # out = y + grid_y  -> temp overwrites, so x is irrelevant
    # grid_y[n, c, h, w] = w (the column index)
    # So: out[n, c, h, w] = relu(y[n, c, h, w] + w)

    # Linear index into the flattened tensor
    total = N * 3 * H * W
    offset = pid * BLOCK
    if offset + BLOCK > total:
        # handle boundary
        mask = tl.arange(0, BLOCK) < (total - offset)
        idx = offset + tl.arange(0, BLOCK)
        # decompose linear index into (n, c, h, w)
        w = idx % W
        h = (idx // W) % H
        c = (idx // (W * H)) % 3
        n = idx // (W * H * 3)
        y_val = tl.load(y_ptr + idx, mask=mask, other=0.0)
        result = tl.maximum(y_val + w.to(y_val.dtype), 0)
        tl.store(out_ptr + idx, result, mask=mask)
    else:
        idx = offset + tl.arange(0, BLOCK)
        w = idx % W
        y_val = tl.load(y_ptr + idx)
        result = tl.maximum(y_val + w.to(y_val.dtype), 0)
        tl.store(out_ptr + idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super(ModelNew, self).__init__()
        self.device = device

    def forward(self, x, y):
        N, C, H, W = y.shape
        out = torch.empty_like(y)
        BLOCK = 1024
        total = N * C * H * W
        grid_size = (total + BLOCK - 1) // BLOCK
        # Cap grid to avoid exceeding limits; use looping if needed
        # For 16*3*32*32 = 491520 elements, BLOCK=1024 -> 480 programs
        _meshgrid_arange_relu_kernel[(grid_size,)](
            x, y, out, N, H, W, BLOCK=BLOCK
        )
        return out
