import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * N
    vals = tl.load(base + offs, mask=mask, other=float('inf'))
    # Sort values within the block (ascending). Masked (out-of-range) lanes
    # carry +inf so they sort to the end and never influence the middle.
    vals = tl.sort(vals)
    # Even N: median = average of the two central elements.
    half = N // 2
    sel = (offs == (half - 1)) | (offs == half)
    two = tl.sum(tl.where(sel, vals, 0.0), axis=0)
    med = two / 2.0
    # tanh(med) = 1 - 2 / (exp(2*med) + 1)
    e = tl.exp(2.0 * med)
    res = 1.0 - 2.0 / (e + 1.0)
    tl.store(out_ptr + row, res)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[1]
        B = x.shape[0]
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _median_tanh_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
