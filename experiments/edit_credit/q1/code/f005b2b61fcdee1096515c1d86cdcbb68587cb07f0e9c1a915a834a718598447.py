import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(
    x_ptr, out_ptr,
    batch_size, input_size, height, width,
    BLOCK_H: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    # each program handles a block of height at a given width column
    # grid: (batch_size * height // BLOCK_H, width)
    h_block = tl.program_id(0)
    w = tl.program_id(1)
    h_start = h_block * BLOCK_H

    # load x block: [BLOCK_I(batch), input_size, BLOCK_H]
    # x layout: [batch, input_size, height, width]
    # stride: batch -> input_size*height*width, input_size -> height*width, height -> width, width -> 1
    base = w
    for i in range(BLOCK_I):
        # for batch index i
        vals = tl.zeros([input_size], dtype=x_ptr.dtype.element_ty)
        # actually we need per-h values; load a [input_size, BLOCK_H] tile
        # x[i, k, h, w] for k in input_size, h in [h_start, h_start+BLOCK_H)
        ptrs = x_ptr + i * (input_size * height * width) \
               + tl.arange(0, input_size) * (height * width) \
               + (h_start + tl.arange(0, BLOCK_H)) * width + w
        tile = tl.load(ptrs)  # [input_size, BLOCK_H]
        # std over input_size dim (dim=1), unbiased (ddof=1)
        mean = tl.sum(tile, axis=0) / input_size
        diff = tile - mean
        var = tl.sum(diff * diff, axis=0) / (input_size - 1)
        std_x = tl.sqrt(var)  # [BLOCK_H]
        # result[i, k, h, w] = std_x[h] * (1 + x[i,k,h,w])
        result = std_x[None, :] * (1 + tile)
        out_ptrs = out_ptr + i * (input_size * height * width) \
                   + tl.arange(0, input_size) * (height * width) \
                   + (h_start + tl.arange(0, BLOCK_H)) * width + w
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
        grid = (batch_size * height // BLOCK_H, width)
        _std_addcmul_kernel[grid](x, out, batch_size, in_size, height, width,
                                  BLOCK_H=BLOCK_H, BLOCK_I=batch_size)
        return out
