import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemm_ln_kernel(A, B, Bias, OUT,
                    M, N, K, eps,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, BLOCK: tl.constexpr):
    # A: (M, K) row-major, B: (N, K) row-major (nn.Linear weight), Bias: (N,)
    # OUT: (M, N) = layer_norm(A @ B.T + Bias, over the N columns)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rmask = rm < M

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

    # LayerNorm over the full row (all N columns), computed in fp32.
    mean = tl.sum(acc, axis=1) / N
    xc = acc - mean[:, None]
    var = tl.sum(xc * xc, axis=1) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd[:, None]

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

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        eps = 1e-5
        BM = 16 if M < 32 else 32
        BN = 32
        BK = 32
        BLOCK = 64
        if self._num_layers == 1:
            K, N = self._dims[0]
            o0 = torch.empty((M, N), device=x.device, dtype=x.dtype)
            _gemm_ln_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
                x, self.layers["layer0"].weight, self.layers["layer0"].bias, o0,
                M, N, K, eps, BM=BM, BN=BN, BK=BK, BLOCK=BLOCK)
            return o0
        if self._num_layers == 2:
            K0, N0 = self._dims[0]
            K1, N1 = self._dims[1]
            o0 = torch.empty((M, N0), device=x.device, dtype=x.dtype)
            _gemm_ln_kernel[(triton.cdiv(M, BM), triton.cdiv(N0, BN))](
                x, self.layers["layer0"].weight, self.layers["layer0"].bias, o0,
                M, N0, K0, eps, BM=BM, BN=BN, BK=BK, BLOCK=BLOCK)
            o1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
            _gemm_ln_kernel[(triton.cdiv(M, BM), triton.cdiv(N1, BN))](
                o0, self.layers["layer1"].weight, self.layers["layer1"].bias, o1,
                M, N1, K1, eps, BM=BM, BN=BN, BK=BK, BLOCK=BLOCK)
            return o1
        if self._num_layers == 3:
            K0, N0 = self._dims[0]
            K1, N1 = self._dims[1]
            K2, N2 = self._dims[2]
            o0 = torch.empty((M, N0), device=x.device, dtype=x.dtype)
            _gemm_ln_kernel[(triton.cdiv(M, BM), triton.cdiv(N0, BN))](
                x, self.layers["layer0"].weight, self.layers["layer0"].bias, o0,
                M, N0, K0, eps, BM=BM, BN=BN, BK=BK, BLOCK=BLOCK)
            o1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
            _gemm_ln_kernel[(triton.cdiv(M, BM), triton.cdiv(N1, BN))](
                o0, self.layers["layer1"].weight, self.layers["layer1"].bias, o1,
                M, N1, K1, eps, BM=BM, BN=BN, BK=BK, BLOCK=BLOCK)
            o2 = torch.empty((M, N2), device=x.device, dtype=x.dtype)
            _gemm_ln_kernel[(triton.cdiv(M, BM), triton.cdiv(N2, BN))](
                o1, self.layers["layer2"].weight, self.layers["layer2"].bias, o2,
                M, N2, K2, eps, BM=BM, BN=BN, BK=BK, BLOCK=BLOCK)
            return o2
        # generic fallback for other layer counts
        cur = x
        for i in range(self._num_layers):
            K, N = self._dims[i]
            layer = self.layers[f"layer{i}"]
            out = torch.empty((M, N), device=cur.device, dtype=cur.dtype)
            _gemm_ln_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
                cur, layer.weight, layer.bias, out,
                M, N, K, eps, BM=BM, BN=BN, BK=BK, BLOCK=BLOCK)
            cur = out
        return cur
