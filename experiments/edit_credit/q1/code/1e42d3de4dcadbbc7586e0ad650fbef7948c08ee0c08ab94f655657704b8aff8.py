import torch
import triton
import triton.language as tl


@triton.jit
def _amax_masked_fill_kernel(
    x_ptr, out_ptr,
    input_dim, height, width,
    mask_value, max_value,
    BLOCK: tl.constexpr,
):
    # Each program handles one batch element: flatten (input_dim*height*width)
    n = input_dim * height * width
    base = tl.program_id(0).to(tl.int64) * n

    # First pass: compute amax over the whole batch element
    amax = tl.full([1], float('-inf'), dtype=tl.float32)
    for off in range(0, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        vals = tl.load(x_ptr + base + idx, mask=mask, other=float('-inf'))
        amax = tl.maximum(amax, tl.max(vals))

    # Second pass: write masked_fill result
    for off in range(0, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        result = tl.where(vals > amax * max_value, mask_value, vals)
        tl.store(out_ptr + base + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, mask_value, max_value):
        super().__init__()
        self.input_dim = input_dim
        self.mask_value = mask_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        n = self.input_dim * height * width
        BLOCK = 1024
        grid = (batch,)
        _amax_masked_fill_kernel[grid](
            x, out,
            self.input_dim, height, width,
            self.mask_value, self.max_value,
            BLOCK=BLOCK,
        )
        return out
