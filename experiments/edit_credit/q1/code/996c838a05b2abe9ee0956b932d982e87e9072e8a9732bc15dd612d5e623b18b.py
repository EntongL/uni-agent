import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(x_ptr, y_ptr, out_ptr, N, C, H, W,
                                 block_h: tl.constexpr, block_w: tl.constexpr):
    # Each program handles one (n, c) slice's HxW tile grid via looping
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C
    # base offset for this (n, c) plane
    plane_base = (n * C + c) * H * W
    h_offsets = tl.arange(0, block_h)
    w_offsets = tl.arange(0, block_w)
    for h0 in range(0, H, block_h):
        for w0 in range(0, W, block_w):
            h_idx = h0 + h_offsets
            w_idx = w0 + w_offsets
            mask = (h_idx[:, None] < H) & (w_idx[None, :] < W)
            ptr_off = plane_base + h_idx[:, None] * W + w_idx[None, :]
            xv = tl.load(x_ptr + ptr_off, mask=mask, other=0.0)
            yv = tl.load(y_ptr + ptr_off, mask=mask, other=0.0)
            # grid_x = h index, grid_y = w index (meshgrid indexing="ij")
            out_val = yv + w_idx[None, :]
            out_val = tl.maximum(out_val, 0.0)
            # note: reference does out = x + grid_x then out = y + grid_y (overwrites)
            tl.store(out_ptr + ptr_off, out_val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super(ModelNew, self).__init__()
        self.device = device

    def forward(self, x, y):
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        block_h = 32
        block_w = 32
        grid = (N * C,)
        _meshgrid_arange_relu_kernel[grid](
            x, y, out, N, C, H, W,
            block_h=block_h, block_w=block_w,
        )
        return out
