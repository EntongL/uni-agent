import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(
    x_ptr, out_ptr,
    height, width,
    INPUT_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    h_block = tl.program_id(0)
    w = tl.program_id(1)
    hb = height // BLOCK_H
    b = h_block // hb
    h_local = (h_block % hb) * BLOCK_H

    rows = tl.arange(0, INPUT_SIZE)[:, None] * (height * width)
    cols = (h_local + tl.arange(0, BLOCK_H))[None, :] * width
    ptrs = x_ptr + b * (INPUT_SIZE * height * width) + rows + cols + w
    tile = tl.load(ptrs)  # [INPUT_SIZE, BLOCK_H]
    mean = tl.sum(tile, axis=0) / INPUT_SIZE
    diff = tile - mean
    var = tl.sum(diff * diff, axis=0) / (INPUT_SIZE - 1)
    std_x = tl.sqrt(var)  # [BLOCK_H]
    result = std_x[None, :] * (1 + tile)
    out_ptrs = out_ptr + b * (INPUT_SIZE * height * width) + rows + cols + w
    tl.store(out_ptrs, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        batch_size, in_size, height, width = x.shape
        out = torch.empty_like(x)
        BLOCK_H = 32
        hb = height // BLOCK_H
        grid = (batch_size * hb, width)
        _std_addcmul_kernel[grid](x, out, height, width,
                                  INPUT_SIZE=in_size, BLOCK_H=BLOCK_H)
        return out
