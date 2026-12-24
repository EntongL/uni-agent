import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(x_ptr, y_ptr, out1_ptr, out2_ptr, in_features, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    logical = (x > 0) & (y < in_features)
    tl.store(out1_ptr + offs, logical.to(tl.float32), mask=mask)
    result = x * x + y * y
    tl.store(out2_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        out1 = torch.empty_like(x)
        out2 = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _kernel[grid](x, y, out1, out2, self.in_features, n_elements, BLOCK=BLOCK)
        return out1, out2
