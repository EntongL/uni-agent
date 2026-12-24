import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # digamma of each element, then inclusive cumsum along dim 0
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    # digamma series: psi(x) = -gamma + sum_{k=0}^{K} (1/(k+1) - 1/(x+k)) - 1/(2(x+K))
    gamma = 0.57721566490153286060651209
    K: tl.constexpr = 64
    k = tl.arange(0, K)
    term = 1.0 / (k + 1.0) - 1.0 / (x[:, None] + k[None, :])
    s = tl.sum(term, axis=1)
    tail = 1.0 / (2.0 * (x + K))
    psi = -gamma + s - tail
    # inclusive cumsum via broadcast: out[i] = sum_{j<=i} psi[j]
    le = (offs[None, :] <= offs[:, None]).to(tl.float32)
    out = tl.sum(le * psi[None, :], axis=1)
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty_like(x)
        BLOCK = max(triton.next_power_of_2(n), 2)
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
