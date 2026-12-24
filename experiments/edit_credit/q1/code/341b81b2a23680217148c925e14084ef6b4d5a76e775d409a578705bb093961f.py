import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(base + cols, mask=mask, other=float('inf'))

    # Encode position into value to break ties for duplicate values.
    epsilon = 1e-6
    adjusted = vals + cols.to(vals.dtype) * epsilon

    half = N // 2

    # Find the half-th smallest (1-indexed) by extracting min half times.
    work = adjusted
    kth_smallest = tl.zeros((), dtype=work.dtype)
    for i in range(half):
        kth_smallest = tl.min(work)
        min_pos = tl.argmax((work == kth_smallest).to(tl.int32), axis=0)
        work = tl.where(cols == min_pos, float('inf'), work)

    # Find the half-th largest (1-indexed) by extracting max half times.
    work2 = adjusted
    kth_largest = tl.zeros((), dtype=work2.dtype)
    for i in range(half):
        kth_largest = tl.max(work2)
        max_pos = tl.argmax((work2 == kth_largest).to(tl.int32), axis=0)
        work2 = tl.where(cols == max_pos, float('-inf'), work2)

    median = (kth_smallest + kth_largest) / 2.0
    result = tl.math.tanh(median)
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
        grid = (x.shape[0],)
        _median_tanh_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
        return out
