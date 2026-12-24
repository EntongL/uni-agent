import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, K, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    ptr = X + pid * K + offs
    x = tl.load(ptr, mask=mask, other=0.0)

    # even K -> average of two middle elements; odd K -> single middle element
    ev = (K % 2) == 0
    lo = (K - 1) // 2
    hi = K // 2

    lo_val = tl.max(tl.where(x >= x[lo], x, -float("inf")))
    hi_val = tl.min(tl.where(x <= x[hi], x, float("inf")))
    med = (lo_val + hi_val) * 0.5
    med = tl.where(ev, med, lo_val)

    y = 2.0 / (1.0 + tl.exp(-2.0 * med)) - 1.0
    tl.store(Out + pid, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        K = x.shape[1]
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _median_tanh_kernel[(N,)](x, out, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
