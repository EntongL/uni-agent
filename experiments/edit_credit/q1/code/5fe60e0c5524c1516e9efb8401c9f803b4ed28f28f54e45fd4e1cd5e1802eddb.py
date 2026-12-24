import torch
import triton
import triton.language as tl


@triton.jit
def _pow_logical_and_kernel(X, Y, OUT_LOGICAL, OUT_POW, NUM_ELEMS, IN_FEATURES: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < NUM_ELEMS
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    logical = (x > 0) & (y < IN_FEATURES)
    tl.store(OUT_LOGICAL + offs, logical.to(tl.float32), mask=mask)
    result = x * x + y * y
    tl.store(OUT_POW + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        logical = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        pow_out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        numel = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _pow_logical_and_kernel[grid](x, y, logical, pow_out, numel, self.in_features, BLOCK_SIZE)
        return logical, pow_out
