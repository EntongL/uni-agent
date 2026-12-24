import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(a_ptr, w_ptr, b_ptr, c_ptr,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rm_mask = rm < M
    rn_mask = rn < N

    acc = tl.zeros((BM, BN), dtype=a_ptr.dtype.element_ty)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        rk_mask = rk < K
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :],
                    mask=rm_mask[:, None] & rk_mask[None, :], other=0.0)
        # W has shape (N, K); we need W^T[k, n] = W[n, k]
        w = tl.load(w_ptr + rn[None, :] * K + rk[:, None],
                    mask=rn_mask[None, :] & rk_mask[:, None], other=0.0)
        acc = tl.dot(a, w, acc)

    bias = tl.load(b_ptr + rn, mask=rn_mask, other=0.0)
    acc = acc + bias[None, :]

    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=rm_mask[:, None] & rn_mask[None, :])


@triton.jit
def _ln_kernel(x_ptr, y_ptr, n_cols, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    mean = tl.sum(x, 0) / n_cols
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    tl.store(y_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )
        self.eps = 1e-5

    def forward(self, x):
        for layer in self.layers.values():
            w = layer.weight
            b = layer.bias
            M, K = x.shape
            N = w.shape[0]
            c = torch.empty((M, N), device=x.device, dtype=x.dtype)
            BM = min(triton.next_power_of_2(M), 64)
            BN = min(triton.next_power_of_2(N), 64)
            BK = min(triton.next_power_of_2(K), 64)
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _gemm_kernel[grid](x, w, b, c, M, N, K, BM=BM, BN=BN, BK=BK)
            y = torch.empty_like(c)
            _ln_kernel[(M,)](c, y, N, self.eps, BLOCK_SIZE=triton.next_power_of_2(N))
            x = y
        return x
