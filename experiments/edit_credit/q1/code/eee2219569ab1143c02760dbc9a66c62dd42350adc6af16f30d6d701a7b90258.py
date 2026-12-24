import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(A, B, Bias, C,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # A: (M, K) row-major, B: (N, K) row-major (nn.Linear weight), Bias: (N,)
    # C: (M, N) = A @ B.T + Bias
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        a_ptrs = A + rm[:, None] * K + rk[None, :]
        b_ptrs = B + rn[None, :] * K + rk[:, None]
        a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        b = tl.load(b_ptrs, mask=(rn[None, :] < N) & (rk[:, None] < K), other=0.0)
        acc = tl.dot(a, b, acc)

    bias = tl.load(Bias + rn, mask=rn < N, other=0.0)
    acc = acc + bias[None, :]

    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _layernorm_kernel(X, OUT,
                      M, N, eps,
                      BLOCK: tl.constexpr):
    # X: (M, N) contiguous; per-row layernorm over the N columns.
    row = tl.program_id(0)
    base = X + row * N

    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        off = start + tl.arange(0, BLOCK)
        x = tl.load(base + off, mask=off < N, other=0.0).to(tl.float32)
        acc += x

    mean = tl.sum(acc) / N
    var = tl.sum(acc * acc) / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    obase = OUT + row * N
    for start in range(0, N, BLOCK):
        off = start + tl.arange(0, BLOCK)
        x = tl.load(base + off, mask=off < N, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        tl.store(obase + off, y.to(OUT.dtype.element_ty), mask=off < N)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )
        self._num_layers = num_layers
        self._dims = [
            (input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)
        ]

    def _run(self, cur, i, M, eps, BM, BN, BK, BLOCK):
        K, N = self._dims[i]
        layer = self.layers[f"layer{i}"]
        out = torch.empty((M, N), device=cur.device, dtype=cur.dtype)
        _gemm_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            cur, layer.weight, layer.bias, out, M, N, K, BM=BM, BN=BN, BK=BK)
        normed = torch.empty_like(out)
        _layernorm_kernel[(M,)](out, normed, M, N, eps, BLOCK=BLOCK)
        return normed

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        eps = 1e-5
        BM = 16 if M < 32 else 32
        BN = 32
        BK = 32
        BLOCK = 64
        if self._num_layers == 1:
            return self._run(x, 0, M, eps, BM, BN, BK, BLOCK)
        if self._num_layers == 2:
            x = self._run(x, 0, M, eps, BM, BN, BK, BLOCK)
            return self._run(x, 1, M, eps, BM, BN, BK, BLOCK)
        if self._num_layers == 3:
            x = self._run(x, 0, M, eps, BM, BN, BK, BLOCK)
            x = self._run(x, 1, M, eps, BM, BN, BK, BLOCK)
            return self._run(x, 2, M, eps, BM, BN, BK, BLOCK)
        cur = x
        for i in range(self._num_layers):
            cur = self._run(cur, i, M, eps, BM, BN, BK, BLOCK)
        return cur
