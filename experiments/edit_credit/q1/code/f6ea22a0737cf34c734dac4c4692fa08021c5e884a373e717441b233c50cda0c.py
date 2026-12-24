import torch
import triton
import triton.language as tl


@triton.jit
def _pow_logical_and_kernel(X, Y, Out1, Out2, n_elements, in_features, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)

    cond = (x > 0) & (y < in_features)
    out1 = tl.where(cond, 1.0, 0.0)
    out2 = x * x + y * y

    tl.store(Out1 + offsets, out1, mask=mask)
    tl.store(Out2 + offsets, out2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        n_elements = x.numel()
        out1 = torch.empty_like(x, dtype=torch.float32)
        out2 = torch.empty_like(x, dtype=torch.float32)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_logical_and_kernel[grid](
            x, y, out1, out2, n_elements, self.in_features, BLOCK_SIZE=BLOCK_SIZE
        )
        return out1, out2
