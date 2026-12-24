import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    work = tl.load(x_ptr + row * N + cols, mask=mask, other=float('inf'))
    # rank of each element = count of strictly smaller elements
    less = tl.sum((work[None, :] < work[:, None]).to(tl.int32), axis=1)
    # torch.median returns the element at sorted index (N-1)//2
    k = (N - 1) // 2
    med = tl.min(tl.where(less == k, work, float('inf')))
    res = tl.math.tanh(med)
    tl.store(out_ptr + row, res)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        n = x.shape[1]
        out = torch.empty((batch,), device=x.device, dtype=torch.float32)
        BLOCK_N = _next_pow2(n)
        _median_tanh_kernel[(batch,)](x, out, n, BLOCK_N=BLOCK_N)
        return out
