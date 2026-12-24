import torch
import triton
import triton.language as tl


@triton.jit
def _pow_logical_and_kernel(
    X, Y, O1, O2,
    in_features,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    in_features_t = tl.full((), in_features, dtype=x.dtype)
    logical = (x > 0) & (y < in_features_t)
    out1 = logical.to(x.dtype)
    out2 = x * x + y * y
    tl.store(O1 + offs, out1, mask=mask)
    tl.store(O2 + offs, out2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        numel = x.numel()
        o1 = torch.empty_like(x)
        o2 = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _pow_logical_and_kernel[grid](
            x, y, o1, o2,
            self.in_features,
            numel,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return o1, o2
