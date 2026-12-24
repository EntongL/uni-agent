import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_min_kernel(x_ptr, w_ptr, out_ptr,
                       M, K, N,
                       K_BLOCK: tl.constexpr, N_BLOCK: tl.constexpr):
    pid_m = tl.program_id(0)
    m_off = pid_m + tl.arange(0, 1)

    min_acc = tl.full([1], float("inf"), tl.float32)
    for kb in range(0, K, K_BLOCK):
        k_off = kb + tl.arange(0, K_BLOCK)
        x_tile = tl.load(x_ptr + m_off * K + k_off)
        for nb in range(0, N, N_BLOCK):
            n_off = nb + tl.arange(0, N_BLOCK)
            w_tile = tl.load(w_ptr + k_off[:, None] * N + n_off[None, :])
            acc = tl.dot(x_tile[:, None], w_tile)
            min_acc = tl.minimum(min_acc, tl.min(acc, 1))
    tl.store(out_ptr + m_off, min_acc)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(in_features, out_features))

    def forward(self, x):
        x = x.contiguous()
        weight = self.weight.contiguous()
        M, K = x.shape
        N = self.out_features

        out = torch.empty((M,), dtype=x.dtype, device=x.device)

        K_BLOCK = _next_pow2(K)
        N_BLOCK = _next_pow2(N)
        grid = (M,)
        _matmul_min_kernel[grid](
            x, weight, out,
            M, K, N,
            K_BLOCK=K_BLOCK, N_BLOCK=N_BLOCK,
        )
        return out
