import torch
import triton
import triton.language as tl


@triton.jit
def _pow_logical_and_kernel(X, Y, O1, O2, in_features, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)

    cond = (x > 0) & (y < in_features)
    o1 = tl.where(cond, 1.0, 0.0)

    o2 = x * x + y * y

    tl.store(O1 + offs, o1, mask=mask)
    tl.store(O2 + offs, o2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        o1 = torch.empty_like(x, dtype=torch.float32)
        o2 = torch.empty_like(x, dtype=torch.float32)

        x = x.contiguous()
        y = y.contiguous()

        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow_logical_and_kernel[grid](x, y, o1, o2, self.in_features, N, BLOCK_SIZE=BLOCK_SIZE)
        return o1, o2
