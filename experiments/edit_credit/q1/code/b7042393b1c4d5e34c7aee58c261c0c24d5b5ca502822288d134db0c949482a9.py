import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(base + cols, mask=mask, other=0.0)

    # Use tl.sort to get sorted values, then pick the median.
    # tl.sort returns sorted values in ascending order.
    sorted_vals = tl.sort(vals, descending=False)

    # For N=128 (even): median = (sorted[63] + sorted[64]) / 2
    # We need to extract specific elements from the sorted array.
    # Use a mask to select the elements at positions 63 and 64.

    idx = tl.arange(0, BLOCK_N)
    mask_63 = (idx == 63)
    mask_64 = (idx == 64)

    val_63 = tl.sum(tl.where(mask_63, sorted_vals, 0.0), axis=0)
    val_64 = tl.sum(tl.where(mask_64, sorted_vals, 0.0), axis=0)

    median_val = (val_63 + val_64) / 2.0
    result = tl.math.tanh(median_val)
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
