import torch
import triton
import triton.language as tl


@triton.jit
def _exp_nan_to_num_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.exp(x)
    # torch.nan_to_num: nan -> 0, +inf -> finfo.max, -inf -> finfo.min
    # Use IEEE comparisons (version-independent, no tl.isnan/tl.isinf needed).
    finfo_max = tl.full([BLOCK], 3.4028234663852886e38, dtype=tl.float32)
    finfo_min = tl.full([BLOCK], -3.4028234663852886e38, dtype=tl.float32)
    y = tl.where(y > finfo_max, finfo_max, y)
    y = tl.where(y < finfo_min, finfo_min, y)
    y = tl.where(y == y, y, 0.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = ((n + BLOCK - 1) // BLOCK,)
        _exp_nan_to_num_kernel[grid](x, y, n, BLOCK=BLOCK)
        return y
