import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_N)
    vals = tl.load(base + offs)
    # Use tl.sort to get sorted values, then pick the median
    sorted_vals = tl.sort(vals)
    # For even N, torch.median returns average of two middle elements
    k1 = N // 2 - 1
    k2 = N // 2
    # Extract elements at positions k1 and k2 from sorted array
    # Use where with arange
    idx = tl.arange(0, BLOCK_N)
    val_k1 = tl.sum(tl.where(idx == k1, sorted_vals, 0.0))
    val_k2 = tl.sum(tl.where(idx == k2, sorted_vals, 0.0))
    median = (val_k1 + val_k2) / 2.0
    result = tl.math.tanh(median)
    tl.store(out_ptr + row, result)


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
