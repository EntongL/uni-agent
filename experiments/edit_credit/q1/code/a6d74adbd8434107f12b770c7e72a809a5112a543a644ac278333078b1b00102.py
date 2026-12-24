import torch
import triton
import triton.language as tl


@triton.jit
def _mul_roll_kernel(x_ptr, out_ptr,
                     batch_size, n_features, height, width,
                     BLOCK_SIZE: tl.constexpr):
    # Each program handles one (batch, feature_out, height_row) slice across width
    b = tl.program_id(0)
    j_out = tl.program_id(1)
    h = tl.program_id(2)

    # source feature index (roll by +1 along dim 1 means out[j] = in[j-1])
    j_in = (j_out - 1) % n_features

    base_offset = (b * n_features + j_in) * height * width + h * width
    block_start = tl.program_id(3) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < width

    vals = tl.load(x_ptr + base_offset + offsets, mask=mask)
    vals = vals * n_features
    out_offset = (b * n_features + j_out) * height * width + h * width + offsets
    tl.store(out_ptr + out_offset, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.n_features = n_features

    def forward(self, x):
        batch_size, n_features, height, width = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        width_blocks = triton.cdiv(width, BLOCK_SIZE)
        grid = (batch_size, n_features, height, width_blocks)
        _mul_roll_kernel[grid](x, out,
                               batch_size, n_features, height, width,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
