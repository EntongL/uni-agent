import torch
import triton
import triton.language as tl


@triton.jit
def _neg_logical_not_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        neg = -x
        result = tl.where(neg == 0, 1, 0)
        tl.store(out_ptr + idx, result.to(x.dtype), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _neg_logical_not_kernel[grid](
            x,
            out,
            n_elements,
            BLOCK=BLOCK,
        )
        return out
