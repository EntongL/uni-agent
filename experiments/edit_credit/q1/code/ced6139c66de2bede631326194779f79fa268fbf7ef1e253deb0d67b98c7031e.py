import torch
import torch.nn as nn
import triton
import triton.language as tl


# Full descending top-K via iterative argmax + ELU, single program.
@triton.jit
def _topk_elu_kernel(x_ptr, out_ptr, N, K, B: tl.constexpr):
    offs = tl.arange(0, B)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))

    for i in tl.range(0, K):
        m = tl.max(x, 0)
        idx = tl.argmax(x, 0)
        mv = tl.where(m > 0, m, tl.exp(m) - 1)
        tl.store(out_ptr + i, mv)
        x = tl.where(offs == idx, float('-inf'), x)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        K = min(self.k, N)
        xflat = x.reshape(-1)
        dev = x.device
        out = torch.empty((K,), device=dev, dtype=x.dtype)
        B = triton.next_power_of_2(N)
        _topk_elu_kernel[(1,)](xflat, out, N, K, B=B)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [128]
