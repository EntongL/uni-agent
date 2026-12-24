import torch
import triton
import triton.language as tl


@triton.jit
def _pow_logical_and_kernel(x_ptr, y_ptr, out1_ptr, out2_ptr, n_elements, in_features):
    pid = tl.program_id(0)
    offs = pid * 256 + tl.arange(0, 256)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    out1 = tl.where((x > 0) & (y < in_features), 1.0, 0.0)
    out2 = x * x + y * y
    tl.store(out1_ptr + offs, out1, mask=mask)
    tl.store(out2_ptr + offs, out2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        out1 = torch.empty_like(x)
        out2 = torch.empty_like(x)
        n_elements = x.numel()
        grid = ((n_elements + 255) // 256,)
        _pow_logical_and_kernel[grid](x, y, out1, out2, n_elements, self.in_features)
        return out1, out2
