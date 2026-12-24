import torch
import triton
import triton.language as tl


@triton.jit
def _ne_where_clamp_kernel(
    x_ptr, y_ptr, out_ptr, threshold, n_elements, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, nprogs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        cond = x != y
        res = tl.where(cond, x, y)
        res = tl.where(res < threshold, res, threshold)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        grid = (256,)
        _ne_where_clamp_kernel[grid](
            x, y, out, self.threshold, n_elements, BLOCK=1024
        )
        return out
