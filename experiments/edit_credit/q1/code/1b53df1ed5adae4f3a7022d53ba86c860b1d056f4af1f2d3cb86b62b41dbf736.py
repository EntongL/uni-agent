import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_logical_and_kernel(x_ptr, y_ptr, out_ptr, n_elements,
                               lower_bound, upper_bound, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, lower_bound), upper_bound)
    y = tl.minimum(tl.maximum(y, lower_bound), upper_bound)
    result = (x != 0) & (y != 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, lower_bound, upper_bound):
        super().__init__()
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _clamp_logical_and_kernel[grid](
            x, y, out, n_elements,
            self.lower_bound, self.upper_bound,
            BLOCK=BLOCK,
        )
        return out
