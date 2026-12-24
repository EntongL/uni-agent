import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # One row per program.  Out-of-range lanes -> +inf so they sort to the end
    # and never enter the lower half.  Sort the whole row ascending; for even N
    # the median is the mean of the two middle order statistics:
    #   median = (s[N/2 - 1] + s[N/2]) / 2        (matches torch.median)
    v = tl.load(x_ptr + row * N + offs, mask=mask, other=float("inf")).to(tl.float32)
    s = tl.sort(v, 0)
    k = N // 2
    lo = tl.where(offs == k - 1, s, 0.0)
    hi = tl.where(offs == k, s, 0.0)
    med = (tl.sum(lo) + tl.sum(hi)) * 0.5

    # Exact float32 tanh (identical to CPU tanh up to a few ulp), avoiding any
    # NPU/CPU tanh mismatch.  tanh(m) = 1 - 2 / (exp(2m) + 1).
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
        B, N = x.shape[0], x.shape[1]
        out = torch.empty((B,), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _median_tanh_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.to(torch.float32)
