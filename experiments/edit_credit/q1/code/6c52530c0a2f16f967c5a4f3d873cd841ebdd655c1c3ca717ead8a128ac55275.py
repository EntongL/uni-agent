import torch
import triton
import triton.language as tl


@triton.jit
def _ne_where_threshold_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    threshold,
    numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK, numel, nprog * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.load(y_ptr + idx, mask=mask)
        cond = x != y
        res = tl.where(cond, x, y)
        res = tl.where(res < threshold, res, threshold)
        tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = (256,)
        _ne_where_threshold_kernel[grid](
            x,
            y,
            out,
            self.threshold,
            numel,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
