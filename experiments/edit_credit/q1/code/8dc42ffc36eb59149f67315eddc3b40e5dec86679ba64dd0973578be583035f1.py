import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    equal = (x == y)
    # torch.clamp(equal, min=0.0, max=1.0): bool already in [0,1], identity on values.
    # Preserve bool dtype of reference output (torch.eq -> bool, clamp preserves dtype).
    tl.store(out_ptr + offs, equal, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_clamp_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
