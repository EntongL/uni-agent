import torch
import triton
import triton.language as tl


@triton.jit
def _pow_logical_and_kernel(X, Y, Out1, Out2, in_features, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    x_gt_0 = x > 0
    y_lt_if = y < in_features
    out1 = tl.where(x_gt_0 & y_lt_if, 1.0, 0.0)
    out2 = x * x + y * y
    tl.store(Out1 + offs, out1, mask=mask)
    tl.store(Out2 + offs, out2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        out1 = torch.empty_like(x, dtype=torch.float32)
        out2 = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_logical_and_kernel[grid](x, y, out1, out2, self.in_features, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
