import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------
@triton.jit
def _linear_kernel(
    X, W, B, Y,
    M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Row-major Linear: Y[m, n] = sum_k X[m, k] * W[n, k] + B[n]."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(X + rm[:, None] * K + rk[None, :])          # (BM, BK)
        w = tl.load(W + rn[:, None] * K + rk[None, :])          # (BN, BK)
        acc = tl.dot(a, tl.trans(w), acc)

    bias = tl.load(B + rn)
    acc = acc + bias[None, :]
    tl.store(Y + rm[:, None] * N + rn[None, :], acc)


@triton.jit
def _relu_inplace_kernel(X, M, N, BN: tl.constexpr):
    """In-place ReLU over an (M, N) row-major tensor."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BN + tl.arange(0, BN)
    rn = pid_n * BN + tl.arange(0, BN)
    offs = rm[:, None] * N + rn[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    v = tl.load(X + offs, mask=mask)
    v = tl.maximum(v, tl.zeros_like(v))
    tl.store(X + offs, v, mask=mask)


@triton.jit
def _cosine_similarity_kernel(
    A, B, OUT,
    N,
    BN: tl.constexpr,
):
    """OUT[m] = sum(A[m,:]*B[m,:]) / (||A[m]||*||B[m]||)."""
    pid_m = tl.program_id(0)
    offs = tl.arange(0, BN)
    mask = offs < N
    a = tl.load(A + pid_m * N + offs, mask=mask, other=0.0)
    b = tl.load(B + pid_m * N + offs, mask=mask, other=0.0)
    num = tl.sum(a * b)
    den = tl.sqrt(tl.sum(a * a) * tl.sum(b * b))
    den = tl.maximum(den, 1e-12)
    tl.store(OUT + pid_m, num / den)


# ---------------------------------------------------------------------------
# Candidate model
# ---------------------------------------------------------------------------
class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        # Mirror the reference nn.Linear init RNG order so parameter values are
        # bit-identical to a fresh nn.Sequential([Linear,ReLU,Linear,ReLU,Linear]).
        # Each nn.Linear init does: weight = empty; kaiming_uniform_(weight, a=sqrt(5));
        # bias = empty; uniform_(-bound, bound) with bound=1/sqrt(fan_in).
        # No RNG ops occur on CPU (empty is not RNG); the generator stream is
        # weight(kaiming) -> bias(uniform) per layer, in layer order.
        in_f = input_shape[1]
        layers = [(in_f, 256), (256, 128), (128, output_size)]
        weights = []
        biases = []
        for fan_in, fan_out in layers:
            w = torch.empty((fan_out, fan_in), dtype=torch.float32)
            torch.nn.init.kaiming_uniform_(w, a=5 ** 0.5)
            b = torch.empty((fan_out,), dtype=torch.float32)
            bound = 1.0 / (fan_in ** 0.5)
            torch.nn.init.uniform_(b, -bound, bound)
            weights.append(w)
            biases.append(b)
        self.l1_w = nn.Parameter(weights[0]); self.l1_b = nn.Parameter(biases[0])
        self.l2_w = nn.Parameter(weights[1]); self.l2_b = nn.Parameter(biases[1])
        self.l3_w = nn.Parameter(weights[2]); self.l3_b = nn.Parameter(biases[2])

    def _matmul(self, x, w, b):
        """Run Linear(x) in Triton: Y[m,n] = sum_k x[m,k]*w[n,k] + b[n]."""
        M, K = x.shape
        N = w.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = min(N, 64)
        BK = min(K, 32)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_kernel[grid](x, w, b, y, M, K, N, BM=BM, BN=BN, BK=BK)
        return y

    def _relu(self, x):
        M, N = x.shape
        BN = 64
        grid = (triton.cdiv(M, BN), triton.cdiv(N, BN))
        _relu_inplace_kernel[grid](x, M, N, BN=BN)
        return x

    def _forward_net(self, x):
        h = self._matmul(x, self.l1_w, self.l1_b)
        self._relu(h)
        h = self._matmul(h, self.l2_w, self.l2_b)
        self._relu(h)
        h = self._matmul(h, self.l3_w, self.l3_b)
        return h

    def forward(self, x1, x2):
        o1 = self._forward_net(x1)
        o2 = self._forward_net(x2)
        M = o1.shape[0]
        N = o1.shape[1]
        out = torch.empty((M,), device=o1.device, dtype=o1.dtype)
        BN = triton.next_power_of_2(max(N, 1))
        _cosine_similarity_kernel[(M,)](o1, o2, out, N, BN=BN)
        return out
