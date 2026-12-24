import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# IEEE-754 exp in Triton.  On this Triton (3.2.0) / Ascend 910 target a plain
# ``tl.exp(x)`` is lowered to a fast approximation (observed: a bf16-ish exp,
# ~1e-3 relative error that grows with the input), which blows the evaluator's
# rtol=1.22e-4.  ``tl.math.log2`` and ``tl.math.exp2`` are the float intrinsics
# that Triton lowers to full-precision hardware, so computing
# exp(x) = 2**(x * log2(e)) matches torch's IEEE-754 exp to fp32 rounding.
# The log2(e) constant is inlined as a literal: this Triton version cannot read
# a module-level global from inside an @triton.jit function.
# ---------------------------------------------------------------------------
@triton.jit
def _ieee_exp(x):
    return tl.math.exp2(x * 1.4426950408889634)


@triton.jit
def _ieee_softmax(H, OUT, N, BN: tl.constexpr):
    # One program per row.  Relu -> (IEEE) softmax -> hardtanh, all per row.
    row = tl.program_id(0)
    offs = tl.arange(0, BN)
    mask = offs < N
    x = tl.load(H + row * N + offs, mask=mask, other=float('-inf'))
    x = tl.maximum(x, 0.0)                       # ReLU
    m = tl.max(x, axis=0)                        # numerically-stable softmax
    e = _ieee_exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    p = tl.minimum(p, 1.0)                       # Hardtanh
    p = tl.maximum(p, -1.0)
    tl.store(OUT + row * N + offs, p, mask=mask)


@triton.jit
def _linear_kernel(X, W, B, OUT,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # out[m, n] = sum_k X[m, k] * W[n, k] + B[n]   (X row-major [M,K],
    # W row-major [N,K] = the nn.Linear weight, B [N]).  fp32 accumulate.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(X + offs_m[:, None] * K + (offs_k[None, :] + _k),
                    mask=(offs_m[:, None] < M), other=0.0)
        b = tl.load(W + offs_n[None, :] * K + (offs_k[:, None] + _k),
                    mask=(offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
    bias = tl.load(B + offs_n, mask=(offs_n < N), other=0.0)
    acc = acc + bias[None, :]
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        M, K1 = x.shape
        N1 = self.hidden_size
        N2 = self.num_classes

        # --- fc1: h = W1 @ x^T + b1, computed in Triton (no torch Linear) ---
        h = torch.empty((M, N1), dtype=x.dtype, device=x.device)
        _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(N1, 64))](
            x, self.fc1.weight, self.fc1.bias, h, M, N1, K1,
            BM=16, BN=64, BK=32)

        # --- ReLU -> Softmax -> Hardtanh, in Triton (IEEE exp) ---
        p = torch.empty_like(h)
        _ieee_softmax[(M,)](h, p, N1, BN=1024)

        # --- fc2: out = W2 @ p^T + b2, computed in Triton ---
        out = torch.empty((M, N2), dtype=x.dtype, device=x.device)
        _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(N2, 16))](
            p, self.fc2.weight, self.fc2.bias, out, M, N2, N1,
            BM=16, BN=16, BK=32)

        return out
