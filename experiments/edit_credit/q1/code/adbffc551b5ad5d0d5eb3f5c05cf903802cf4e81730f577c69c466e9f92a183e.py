import torch
import triton
import triton.language as tl


@triton.jit
def _exp_nan_to_num_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.exp(x)
    fmax = tl.finfo(tl.float32).max
    # nan_to_num: NaN -> 0, +inf -> +max, -inf -> -max
    # exp(NaN)=NaN, exp(+inf)=+inf, exp(-inf)=0
    y = tl.where(y != y, 0.0, y)
    y = tl.where(y == float("inf"), fmax, y)
    y = tl.where(y == float("-inf"), -fmax, y)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = ((n + BLOCK - 1) // BLOCK,)
        _exp_nan_to_num_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
