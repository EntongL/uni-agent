import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * n
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(base + offs, mask=mask, other=0.0)
    sorted_x = tl.sort(x)
    even = (n % 2) == 0
    half = n // 2
    if even:
        a = tl.sum(tl.where(offs == half - 1, sorted_x, 0.0))
        b = tl.sum(tl.where(offs == half, sorted_x, 0.0))
        med = (a + b) * 0.5
    else:
        med = tl.sum(tl.where(offs == half, sorted_x, 0.0))
    e = tl.exp(2.0 * med)
    res = (e - 1.0) / (e + 1.0)
    tl.store(out_ptr + pid, res)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty(B, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _median_tanh_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
