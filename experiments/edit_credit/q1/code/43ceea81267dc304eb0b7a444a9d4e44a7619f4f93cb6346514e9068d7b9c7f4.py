import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elu(x):
    return tl.where(x > 0.0, x, 1.0 - tl.exp(-x))


@triton.jit
def _topk_elu_kernel(X, Out, n_elem, k, BLOCK: tl.constexpr):
    """Single program: load full vector, iteratively extract k largest (desc), apply ELU."""
    base = tl.arange(0, BLOCK)
    mask = base < n_elem
    V = tl.load(X + base, mask=mask, other=float('-inf'))

    for i in range(0, k):
        m = tl.max(V, 0)
        tl.store(Out + i, _elu(m))
        V = tl.where(V == m, float('-inf'), V)


def _triton_topk_elu(x: torch.Tensor, k: int) -> torch.Tensor:
    x2 = x.contiguous().view(-1)
    n_elem = x2.numel()
    out = torch.empty(k, dtype=x2.dtype, device=x2.device)
    block = triton.next_power_of_2(max(n_elem, 1))
    _topk_elu_kernel[(1,)](x2, out, n_elem, k, BLOCK=block)
    return out


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k
        self.elu = nn.ELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.k
        if not (isinstance(k, int) and 1 <= k <= x.numel()):
            tv, _ = torch.topk(x, k)
            return self.elu(tv)
        return _triton_topk_elu(x, k)
