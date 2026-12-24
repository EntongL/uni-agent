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
    # Reference applies repeat_interleave twice along dim=0 (batch).
    # out[ob, h, w] = x[ob // (repeats*repeats), h, w]
    ob = tl.program_id(0)
    h = tl.program_id(1)
    src_b = ob // (repeats * repeats)

    in_row = (src_b * height + h) * width
    out_row = (ob * height + h) * width
    for w_start in range(0, width, BLOCK):
        w = w_start + tl.arange(0, BLOCK)
        mask = w < width
        val = tl.load(x_ptr + in_row + w, mask=mask, other=0.0)
        tl.store(out_ptr + out_row + w, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        repeats = self.repeats
        batch, height, width = x.shape
        out = torch.empty((batch * repeats * repeats, height, width), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (batch * repeats * repeats, height)
        _repeat_interleave_kernel[grid](
            x, out, batch, height, width, repeats,
            BLOCK=BLOCK,
        )
        return out
