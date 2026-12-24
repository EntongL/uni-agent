import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_isneginf_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    z = tl.maximum(x, y)
    w = z == float('-inf')
    tl.store(out_ptr + offs, w, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, x_shape):
        super().__init__()
        self.x = torch.nn.Parameter(torch.randn(*x_shape))

    def forward(self, y):
        out = torch.empty(y.shape, dtype=torch.bool, device=y.device)
        n_elements = y.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _maximum_isneginf_kernel[grid](self.x, y, out, n_elements, BLOCK=BLOCK)
        return out
