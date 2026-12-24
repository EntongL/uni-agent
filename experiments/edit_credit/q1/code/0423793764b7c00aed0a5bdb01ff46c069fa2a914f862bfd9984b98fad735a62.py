import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elu(x):
    return tl.where(x > 0.0, x, 1.0 - tl.exp(-x))


@triton.jit
def _topk_elu_lastdim_kernel(X, Out, num_rows, M, k, BLOCK: tl.constexpr):
    """One program per row. topk over last dim (length M), k largest descending, apply ELU.
    X: [num_rows, M] contiguous. Out: [num_rows, k] contiguous."""
    row = tl.program_id(0)
    base = tl.arange(0, BLOCK)
    msk = base < M
    V = tl.load(X + row * M + base, mask=msk, other=float('-inf'))

    kb = tl.arange(0, BLOCK)
    kmask = kb < k
    for i in tl.range(0, k):
        m = tl.max(V, 0)
        tl.store(Out + row * k + i, _elu(m))
        V = tl.where(V == m, float('-inf'), V)
    # ensure tail of Out row (indices >= k within BLOCK) not written; only k used


def _triton_topk_lastdim(x: torch.Tensor, k: int) -> torch.Tensor:
    x2 = x.contiguous()
    M = x2.shape[-1]
    num_rows = x2.numel() // M
    xc = x2.view(num_rows, M)
    out = torch.empty((num_rows, k), dtype=x2.dtype, device=x2.device)
    block = triton.next_power_of_2(max(M, 1))
    _topk_elu_lastdim_kernel[(num_rows,)](xc, out, num_rows, M, k, BLOCK=block)
    return out.view(*x2.shape[:-1], k)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k
        self.elu = nn.ELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.k
        if not (isinstance(k, int) and 1 <= k <= x.shape[-1]):
            tv, _ = torch.topk(x, k)
            return self.elu(tv)
        return _triton_topk_lastdim(x, k)
