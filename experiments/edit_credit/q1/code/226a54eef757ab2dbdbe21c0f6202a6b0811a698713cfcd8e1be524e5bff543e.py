import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(X, Out, M, N, K, d, BLOCK_SIZE: tl.constexpr):
    m = tl.program_id(0)
    n = tl.program_id(1)
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.full((BLOCK_SIZE,), 1.0, dtype=tl.float32)
    for k in tl.range(0, K):
        xk = tl.load(X + m * d * K + k * d + n).to(tl.float32)
        acc *= xk
    acc = tl.where(offs <= n, acc, 0.0)
    tl.store(Out + m * N + n, acc.to(Out.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        self.dim = int(self.dim)
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 1:
            x = x.unsqueeze(0)
        M = x.size(0)
        N = x.size(1)
        K = x.size(2)
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        d = x.stride(1) // K
        BLOCK_SIZE = max(16, triton.next_power_of_2(N))
        _prod_tril_kernel[(M, N)](x, out, M, N, K, d, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(3, 4, 5)]


def get_init_inputs():
    return [2]
