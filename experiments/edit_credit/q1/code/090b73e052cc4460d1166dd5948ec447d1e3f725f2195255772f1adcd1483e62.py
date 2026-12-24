import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_topk_kernel(x_ptr, out_ptr, width, k, max_value,
                        BLOCK_W: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * width
    # Load the full row (width <= BLOCK_W) and clamp.
    cols = tl.arange(0, BLOCK_W)
    mask = cols < width
    vals = tl.load(base + cols, mask=mask, other=float('-inf'))
    vals = tl.minimum(vals, max_value)

    # Iteratively select top-k by masking out already-selected max.
    for i in range(k):
        m = tl.max(vals)
        # store the i-th largest
        tl.store(out_ptr + row * k + i, m)
        # remove one occurrence of the max
        vals = tl.where(vals == m, float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, max_value, k):
        super().__init__()
        self.max_value = max_value
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        batch, height, width = x.shape
        out = torch.empty((batch * height, self.k), dtype=x.dtype, device=x.device)
        BLOCK_W = triton.next_power_of_2(width)
        _clamp_topk_kernel[(batch * height,)](
            x, out, width, self.k, self.max_value,
            BLOCK_W=BLOCK_W, BLOCK_K=self.k,
        )
        return out.view(batch, height, self.k)
