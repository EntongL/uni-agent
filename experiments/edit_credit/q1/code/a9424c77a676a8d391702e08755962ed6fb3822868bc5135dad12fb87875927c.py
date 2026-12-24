import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemm_ln_kernel(A, B, Bias, OUT,
                    M, N, K, eps,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # A: (M, K) row-major, B: (N, K) row-major (nn.Linear weight), Bias: (N,)
    # OUT: (M, N) = layer_norm(A @ B.T + Bias, over the N columns)
    # Single fused GEMM + LayerNorm kernel: one launch per layer.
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
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)

    bias = tl.load(Bias + rn, mask=rn < N, other=0.0)
    acc = acc + bias[None, :]

    # LayerNorm over the full row (all N columns). Reduce along the contiguous
    # (column) axis for a reliable reduction on this backend: transpose so the
    # row's N values sit on axis 0, then sum over axis 0.
    t = tl.trans(acc)                      # (BN, BM): rows = columns, cols = M-rows
    col = tl.sum(t, axis=0)                # (BM,) sum over N
    col2 = tl.sum(t * t, axis=0)           # (BM,) sum of squares over N
    mean = col / N
    var = col2 / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    y = (acc - mean[:, None]) * rstd[:, None]

    o_ptrs = OUT + rm[:, None] * N + rn[None, :]
    tl.store(o_ptrs, y.to(OUT.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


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

    def _run(self, cur, i, M, eps, BM, BN, BK):
        K, N = self._dims[i]
        layer = self.layers[f"layer{i}"]
        out = torch.empty((M, N), device=cur.device, dtype=cur.dtype)
        _gemm_ln_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            cur, layer.weight, layer.bias, out, M, N, K, eps, BM=BM, BN=BN, BK=BK)
        return out

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        eps = 1e-5
        BM = 16 if M < 32 else 32
        BN = 32
        BK = 32
        if self._num_layers == 1:
            return self._run(x, 0, M, eps, BM, BN, BK)
        if self._num_layers == 2:
            x = self._run(x, 0, M, eps, BM, BN, BK)
            return self._run(x, 1, M, eps, BM, BN, BK)
        if self._num_layers == 3:
            x = self._run(x, 0, M, eps, BM, BN, BK)
            x = self._run(x, 1, M, eps, BM, BN, BK)
            return self._run(x, 2, M, eps, BM, BN, BK)
        cur = x
        for i in range(self._num_layers):
            cur = self._run(cur, i, M, eps, BM, BN, BK)
        return cur
