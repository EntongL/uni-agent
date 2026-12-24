import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(x_ptr, y_ptr, out_ptr, N, C, H, W,
                                 block_h: tl.constexpr, block_w: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    h0 = pid_hw * block_h
    w0 = 0

    # offsets for this tile
    h_off = h0 + tl.arange(0, block_h)
    w_off = w0 + tl.arange(0, block_w)

    # base pointer for this (n, c) slice: element index = c*H*W + h*W + w
    base = (pid_n * C + pid_c) * H * W

    h_mask = h_off < H
    # full block in w since W == block_w
    idx = base + h_off[:, None] * W + w_off[None, :]

    x_val = tl.load(x_ptr + idx, mask=h_mask[:, None], other=0.0)
    y_val = tl.load(y_ptr + idx, mask=h_mask[:, None], other=0.0)

    # grid_x = h (arange over dim 2), grid_y = w (arange over dim 3)
    grid_x = h_off[:, None].to(tl.float32)
    grid_y = w_off[None, :].to(tl.float32)

    out = x_val + grid_x
    out = y_val + grid_y
    out = tl.maximum(out, 0.0)

    tl.store(out_ptr + idx, out, mask=h_mask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super(ModelNew, self).__init__()
        self.device = device

    def forward(self, x, y):
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        block_h = 32
        block_w = W
        grid = (N, C, tl.cdiv(H, block_h))
        _meshgrid_arange_relu_kernel[grid](
            x, y, out, N, C, H, W,
            block_h=block_h, block_w=block_w,
        )
        return out
