import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    x_ptr, out_ptr,
    batch, height, width,
    repeats,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, height) row of the input.
    # Output row length = width * repeats.
    b = tl.program_id(0)
    h = tl.program_id(1)

    # Input row: x[b, h, :]
    in_row = b * height * width + h * width

    # For each output column oc in [0, width*repeats):
    #   source column = oc // repeats
    # out[b, h, oc] = x[b, h, oc // repeats]
    total_out = width * repeats
    for oc_start in range(0, total_out, BLOCK):
        oc = oc_start + tl.arange(0, BLOCK)
        mask = oc < total_out
        src_col = oc // repeats
        val = tl.load(x_ptr + in_row + src_col, mask=mask, other=0.0)
        tl.store(out_ptr + (b * height * width + h * width) * repeats + oc, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        repeats = self.repeats
        batch, height, width = x.shape
        out = torch.empty((batch, height, width * repeats * repeats), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (batch, height)
        _repeat_interleave_kernel[grid](
            x, out, batch, height, width, repeats,
            BLOCK=BLOCK,
        )
        return out
