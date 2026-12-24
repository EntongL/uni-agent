import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_min_kernel(x_ptr, w_ptr, out_ptr,
                       M, K, N,
                       K_BLOCK: tl.constexpr, N_BLOCK: tl.constexpr):
    # One program per output row; no grid-size arithmetic, no min().
    pid_m = tl.program_id(0)
    rm = pid_m + tl.arange(0, 1)

    rk = tl.arange(0, K_BLOCK)
    x_row = tl.load(x_ptr + rm * K + rk)            # [1, K]
    x_row = x_row.to(tl.float32)

    rn = tl.arange(0, N_BLOCK)
    min_acc = tl.full([1], float("inf"), tl.float32)
    for nb in range(0, N, N_BLOCK):
        n_off = nb + rn
        w_tile = tl.load(w_ptr + rk[:, None] * N + n_off[None, :])  # [K, N_BLOCK]
        y = tl.dot(x_row, w_tile)                         # [1, N_BLOCK]
        min_acc = tl.minimum(min_acc, tl.min(y, 1))

    tl.store(out_ptr + rm, min_acc.to(out_ptr.dtype.element_ty))


def _pow2(x):
    n = 1
    while n < x:
        n = n << 1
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

        K_BLOCK = _pow2(K)
        N_BLOCK = _pow2(N)
        grid = (M,)
        _matmul_min_kernel[grid](
            x, weight, out,
            M, K, N,
            K_BLOCK=K_BLOCK, N_BLOCK=N_BLOCK,
        )
        return out
