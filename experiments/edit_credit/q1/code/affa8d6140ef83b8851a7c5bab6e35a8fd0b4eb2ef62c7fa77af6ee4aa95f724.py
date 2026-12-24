import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(
    x_ptr, out_ptr,
    batch_size, height, width,
    INPUT_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # grid: (batch_size * height // BLOCK_H, width // BLOCK_W)
    h_block = tl.program_id(0)
    w_block = tl.program_id(1)
    hb = height // BLOCK_H
    wb = width // BLOCK_W
    b = h_block // hb
    h_start = (h_block % hb) * BLOCK_H
    w_start = w_block * BLOCK_W

    # load [INPUT_SIZE, BLOCK_H, BLOCK_W] tile
    # x[b, k, h, w]: stride k = height*width, h = width, w = 1
    k_idx = tl.arange(0, INPUT_SIZE)[:, None, None] * (height * width)
    h_idx = (h_start + tl.arange(0, BLOCK_H))[None, :, None] * width
    w_idx = (w_start + tl.arange(0, BLOCK_W))[None, None, :]
    ptrs = x_ptr + b * (INPUT_SIZE * height * width) + k_idx + h_idx + w_idx
    tile = tl.load(ptrs)  # [INPUT_SIZE, BLOCK_H, BLOCK_W]
    mean = tl.sum(tile, axis=0) / INPUT_SIZE
    diff = tile - mean
    var = tl.sum(diff * diff, axis=0) / (INPUT_SIZE - 1)
    std_x = tl.sqrt(var)  # [BLOCK_H, BLOCK_W]
    result = std_x[None, :, :] * (1 + tile)
    out_ptrs = out_ptr + b * (INPUT_SIZE * height * width) + k_idx + h_idx + w_idx
    tl.store(out_ptrs, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        batch_size, in_size, height, width = x.shape
        out = torch.empty_like(x)
        BLOCK_H = 16
        BLOCK_W = 256
        hb = height // BLOCK_H
        wb = width // BLOCK_W
        grid = (batch_size * hb, wb)
        _std_addcmul_kernel[grid](x, out, batch_size, height, width,
                                  INPUT_SIZE=in_size, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
