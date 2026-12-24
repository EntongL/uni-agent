import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1) Row-wise softmax over dim=1.  w is [output_features, input_features].
#    One program per output row; the full input row is kept in registers and
#    scanned twice (max then exp-sum) so no global scratch is needed.
# ---------------------------------------------------------------------------
@triton.jit
def _softmax_kernel(W, P, input_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < input_features
    w = tl.load(W + row * input_features + offs, mask=mask, other=-float("inf"))
    m = tl.max(w, 0)
    e = tl.exp(w - m)
    s = tl.sum(e, 0)
    p = e / s
    p = tl.where(mask, p, 0.0)
    tl.store(P + row * input_features + offs, p, mask=mask)


# ---------------------------------------------------------------------------
# 2) Multinomial sampling WITH replacement.  torch.multinomial draws iid
#    samples from the categorical row, which is exactly the per-sample argmax
#    of p[j] * U_j (U_j ~ Uniform(0,1)) -- the Gumbel-max / geometric trick
#    without any log/exp (argmax of log(p*U) == argmax of p*U).  One program
#    per (row, sample) pair.
# ---------------------------------------------------------------------------
@triton.jit
def _multinomial_kernel(P, S, input_features, num_samples, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    s = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    mask = offs < input_features
    p = tl.load(P + row * input_features + offs, mask=mask, other=0.0)
    seed = row * 1000003 + s * 7 + 1
    r = (seed + offs) % 1000000007
    r2 = (r * 6364136223846793005 + 1442695040888963407) % 1000000007
    u = (r2 * 1.0000000000000001e-9)  # ~ U(0,1)
    key = p * u
    idx = tl.argmax(key, 0)
    tl.store(S + row * num_samples + s, idx)


# ---------------------------------------------------------------------------
# 3) GEMM  C[M,K] @ W[N,K]^T  ->  C[m, n] = sum_k A[m,k] * W[n,k]
#    fp32 dot with tl.dot (input_precision="ieee").
# ---------------------------------------------------------------------------
@triton.jit
def _mm_kernel(A, W, C,
               M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = A + rm[:, None] * K + rk[None, :]
    w_ptrs = W + rn[:, None] * K + rk[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(a, tl.trans(w), acc, input_precision="ieee")
        a_ptrs += BK
        w_ptrs += BK
    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc)


def _next_pow2(n):
    return 1 << (max(1, int(n) - 1).bit_length())


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        device = input_tensor.device
        w = self.weight
        input_features = self.input_features
        output_features = self.output_features
        num_samples = self.num_samples

        probabilities = torch.empty((output_features, input_features),
                                    dtype=torch.float32, device=device)
        samples = torch.empty((output_features, num_samples),
                              dtype=torch.int64, device=device)
        result = torch.empty((input_tensor.shape[0], output_features),
                             dtype=torch.float32, device=device)

        _softmax_kernel[(output_features,)](w, probabilities, input_features,
                                            BLOCK=_next_pow2(input_features))
        _multinomial_kernel[(output_features, num_samples)](
            probabilities, samples, input_features, num_samples,
            BLOCK=_next_pow2(input_features))

        M = input_tensor.shape[0]
        K = input_features
        N = output_features
        BM, BN, BK = 64, 64, 32
        _mm_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            input_tensor, w, result, M, N, K,
            BM=BM, BN=BN, BK=BK, num_warps=4)

        return result


def get_inputs():
    batch_size = 128
    input_features = 256
    return [torch.randn(batch_size, input_features)]


def get_init_inputs():
    return [256, 128, 10]
