import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    v = tl.load(base + offs, mask=mask, other=float('inf'))

    # Sort the row ascending; N is even so the median is the average of the
    # two middle elements (matching torch.median, which for even length
    # returns the mean of the two central values).
    s = tl.sort(v, 0)
    m1 = BLOCK_N // 2 - 1
    m2 = BLOCK_N // 2
    a = tl.where(offs == m1, s, 0.0).sum()
    b = tl.where(offs == m2, s, 0.0).sum()
    med = (a + b) * 0.5
    res = tl.math.tanh(med)
    tl.store(out_ptr + row, res)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        B, N = x.shape
        x = x.contiguous()
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _median_tanh_kernel[(B,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
