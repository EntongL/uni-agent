import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, Out,
                        S1, S2, S3,
                        RED,
                        BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # X shape [batch, input_size, height, width]; reduction over dim=1 (input_size)
    base = X + row * S1 * S2 * S3

    # Pass 1: sum and sum-of-squares over dim=1
    sumv = tl.zeros((), dtype=X.dtype.element_ty)
    sumsq = tl.zeros((), dtype=X.dtype.element_ty)
    for r in range(RED):
        off = r * S2 * S3
        mask = tl.arange(0, BLOCK) < S2 * S3
        x = tl.load(base + off + tl.arange(0, BLOCK), mask=mask)
        sumv += tl.sum(x)
        sumsq += tl.sum(x * x)

    # Sample standard deviation (torch.std default, unbiased=True, ddof=1)
    n = RED.to(X.dtype.element_ty)
    mean = sumv / n
    # E[x^2] - mean^2
    var = sumsq / n - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var * n / (n - 1.0))

    # Pass 2: out = std + std * x
    for r in range(RED):
        off = r * S2 * S3
        mask = tl.arange(0, BLOCK) < S2 * S3
        idx = off + tl.arange(0, BLOCK)
        x = tl.load(base + idx, mask=mask)
        res = std + std * x
        tl.store(Out + row * S1 * S2 * S3 + idx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        out = torch.empty_like(x)
        batch, input_size, height, width = x.shape
        RED = input_size
        BLOCK = triton.next_power_of_2(height * width)
        _std_addcmul_kernel[(batch,)](
            x, out,
            input_size, height, width,
            RED,
            BLOCK=BLOCK,
        )
        return out
