import torch
import triton
import triton.language as tl


@triton.jit
def _ne_where_kernel(
    x_ptr, y_ptr, out_ptr, n_elements, threshold, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        res = tl.where(x != y, x, y)
        res = tl.where(res < threshold, res, threshold)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        res = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _ne_where_kernel[grid](
            x, y, res, n_elements, self.threshold, BLOCK=BLOCK
        )
        return res
