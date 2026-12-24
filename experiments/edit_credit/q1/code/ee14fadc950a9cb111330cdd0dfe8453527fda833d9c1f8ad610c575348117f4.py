import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_bias_relu_kernel(A, B, C, bias,
                           M, N, K,
                           bias_enabled: tl.constexpr, relu_enabled: tl.constexpr,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """C[M, N] = A[M, K] @ B[K, N] (+ bias) (optionally ReLU), all row-major fp32."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N
    if bias_enabled:
        acc = acc + tl.load(bias + offs_n)[None, :]
    if relu_enabled:
        acc = tl.maximum(acc, 0.0)
    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


@triton.jit
def _cosine_kernel(X1, X2, OUT, K, BLOCK_K: tl.constexpr):
    """OUT[m] = dot(x1,x2) / (sqrt(s1*s2) + 1e-8) for each row m of [B, K].

    torch.cosine_similarity computes norm(x1)*norm(x2) = sqrt(s1)*sqrt(s2) = sqrt(s1*s2),
    so sqrt(s1*s2) matches the reference denominator (both sqrt'd in fp32)."""
    pid_m = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    x1 = tl.load(X1 + pid_m * K + offs_k)
    x2 = tl.load(X2 + pid_m * K + offs_k)
    dot = tl.sum(x1 * x2)
    s1 = tl.sum(x1 * x1)
    s2 = tl.sum(x2 * x2)
    tl.store(OUT + pid_m, dot / (tl.sqrt(s1 * s2) + 1e-8))


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(input_shape[1], 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, output_size)
        )
        # Live views of the nn.Linear parameters so forward(x1, x2) drives Triton
        # kernels without changing the reference forward signature.
        self._w0 = self.sequential[0].weight
        self._b0 = self.sequential[0].bias
        self._w1 = self.sequential[2].weight
        self._b1 = self.sequential[2].bias
        self._w2 = self.sequential[4].weight
        self._b2 = self.sequential[4].bias

    def _linear(self, X, W, bias, relu):
        """X [B, K] fp32 contiguous; W [N, K] (nn.Linear weight); bias [N] -> [B, N] fp32."""
        B, K = X.shape
        N = W.shape[0]
        WT = W.t().contiguous()          # [K, N]
        Y = torch.empty((B, N), device=X.device, dtype=X.dtype)
        _gemm_bias_relu_kernel[(B, N)](X, WT, Y, bias, B, N, K,
                                       bias_enabled=True, relu_enabled=relu,
                                       BLOCK_M=32, BLOCK_N=32, BLOCK_K=32)
        return Y

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        f1 = self._linear(x1, self._w0, self._b0, True)
        f1 = self._linear(f1, self._w1, self._b1, True)
        f1 = self._linear(f1, self._w2, self._b2, False)
        f2 = self._linear(x2, self._w0, self._b0, True)
        f2 = self._linear(f2, self._w1, self._b1, True)
        f2 = self._linear(f2, self._w2, self._b2, False)

        B = f1.shape[0]
        O = f1.shape[1]
        out = torch.empty((B,), device=f1.device, dtype=f1.dtype)
        _cosine_kernel[(B,)](f1, f2, out, O, BLOCK_K=triton.next_power_of_2(O))
        return out
