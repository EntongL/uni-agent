import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, R, K: tl.constexpr, BLOCK: tl.constexpr):
    # X: [N, R, K] contiguous; reduce min over axis 1 (size R) -> [N, K]
    pid = tl.program_id(0)
    k = pid % K
    n = pid // K
    offs = tl.arange(0, BLOCK)
    mask = offs < R
    x = tl.load(X + (n * R + offs) * K + k, mask=mask, other=float('inf'))
    m = tl.min(x)
    tl.store(Out + n * K + k, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        s = x.shape
        n = s[0]
        r = s[1]
        k = x.numel() // (n * r)
        out = torch.empty((n, k), dtype=x.dtype, device=x.device)
        grid = (n * k,)
        _min_mul_kernel[grid](x, out, r, K=k, BLOCK=triton.next_power_of_2(r))
        return out
