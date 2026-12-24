import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    K, N,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BN + tl.arange(0, BN)
    k = tl.arange(0, K)

    # out[m, n] = elu( hardshrink( sum_k x[m,k] * W[n,k] + b[n] ) )
    # per-(m, n) scalar dot-product: W[n, k] row-major contiguous, x[m, k] contiguous.
    w_row = tl.load(w_ptr + offs_n[:, None] * K + k[None, :])   # (BN, K)
    b_col = tl.load(b_ptr + offs_n)                             # (BN,)

    acc = tl.zeros((BN,), dtype=tl.float32)
    for _ in range(K):
        xv = tl.load(x_ptr + pid_m * K + k)                     # (K,)
        acc += tl.sum(w_row * xv[None, :], 1)                   # (BN,)

    acc += b_col

    # elu(x, alpha=1.0): x if x > 0 else expm1(x)
    elu = tl.where(acc > 0, acc, tl.exp(acc) - 1.0)
    # hardshrink(x, lambda=0.5): x if x < -0.5 or x > 0.5 else 0
    hs = tl.where((elu < -0.5) | (elu > 0.5), elu, 0.0)

    out_ptrs = out_ptr + pid_m * N + offs_n
    tl.store(out_ptrs, hs.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        bias = self.linear.bias
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BN = 64
        grid = (M, triton.cdiv(N, BN))
        _linear_elu_hardshrink_kernel[grid](
            x, w, bias, out, K, N,
            BN=BN,
        )
        return out
