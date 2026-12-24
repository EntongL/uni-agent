import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * N + tl.arange(0, BLOCK_N))
    # median: for even N, average of two middle elements
    sorted_x = tl.sort(x)
    half = N // 2
    a = tl.load(X + row * N + half - 1)  # placeholder, replaced below
    # compute the two middle values from sorted
    # use gather via where on arange
    idx = tl.arange(0, BLOCK_N)
    lo = tl.sum(tl.where(idx == half - 1, sorted_x, 0))
    hi = tl.sum(tl.where(idx == half, sorted_x, 0))
    med = (lo + hi) / 2
    result = tl.math.tanh(med)
    tl.store(Out + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _median_tanh_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
