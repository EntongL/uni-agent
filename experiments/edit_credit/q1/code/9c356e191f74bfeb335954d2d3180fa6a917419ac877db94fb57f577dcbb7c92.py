import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(
    A, W, B, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    a_ptrs = A + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = W + (offs_k[:, None] * N) + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs)
        acc += tl.dot(a, w)
        a_ptrs += BK
        w_ptrs += BK * N
    b_ptrs = B + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(b_ptrs, acc.to(B.dtype.element_ty), mask=m_mask[:, None])


@triton.jit
def _layer_norm_kernel(
    X, Mean, Var, Out, N, eps,
    BN: tl.constexpr,
):
    row = tl.program_id(0)
    x_ptrs = X + row * N
    cols = tl.arange(0, BN)
    x = tl.load(x_ptrs + cols)
    x = x.to(tl.float32)
    mean = tl.sum(x) / N
    centered = x - mean
    var = tl.sum(centered * centered) / N
    y = centered * tl.math.rsqrt(var + eps)
    tl.store(Mean + row, mean)
    tl.store(Var + row, var)
    tl.store(Out + row * N + cols, y.to(X.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        eps = 1e-5
        cur = x
        for layer in self.layers.values():
            w = layer.weight  # (out, in)
            bias = layer.bias  # (out,)
            out_dim = w.shape[0]
            in_dim = w.shape[1]
            rows = cur.shape[0]
            y = torch.empty((rows, out_dim), dtype=cur.dtype, device=cur.device)
            BM = 16 if rows <= 16 else 32
            BN = 32
            BK = 32
            grid = (tl.cdiv(rows, BM) * tl.cdiv(out_dim, BN),)
            _matmul_kernel[grid](cur, w, y, rows, out_dim, in_dim, BM=BM, BN=BN, BK=BK)
            mean = torch.empty((rows,), dtype=torch.float32, device=cur.device)
            var = torch.empty((rows,), dtype=torch.float32, device=cur.device)
            normed = torch.empty((rows, out_dim), dtype=cur.dtype, device=cur.device)
            _layer_norm_kernel[(rows,)](y, mean, var, normed, out_dim, eps, BN=out_dim)
            cur = bias[None, :] + normed
        return cur
