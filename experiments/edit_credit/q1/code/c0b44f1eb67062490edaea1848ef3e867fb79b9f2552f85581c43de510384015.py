import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# K1: row-wise softmax over W [OF, IF] -> P [OF, IF]
# W is (output_features, input_features); softmax is taken over dim=1 (input_features).
# One program per row (output feature).
# ----------------------------------------------------------------------------
@triton.jit
def _softmax_row_kernel(W, P, IF, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < IF
    w = tl.load(W + row * IF + offs, mask=mask)
    wmax = tl.max(w, 0)
    e = tl.exp(w - wmax)
    denom = tl.sum(e, 0)
    p = e / denom
    tl.store(P + row * IF + offs, p, mask=mask)


# ----------------------------------------------------------------------------
# K2: multinomial sampling over P [OF, IF] with replacement -> idx [OF, NS].
# One program per row.  Rejection sampling against the cumulative distribution:
# a uniform draw u maps to bucket index = number of CDF entries <= u.
# Vectorised over the NS draws via tl.rand(seed, counter).  (Supporting step of
# the reference's weight -> probabilities -> samples -> result data flow.)
# ----------------------------------------------------------------------------
@triton.jit
def _multinomial_kernel(P, IDX, IF, NS, BLOCK_SIZE: tl.constexpr, NSB: tl.constexpr):
    row = tl.program_id(0)
    poffs = tl.arange(0, BLOCK_SIZE)
    pmask = poffs < IF
    p = tl.load(P + row * IF + poffs, mask=pmask, other=0.0)
    cdf = tl.cumsum(p, 0)
    total = tl.sum(p, 0)
    cdf = cdf / total

    soffs = tl.arange(0, NSB)
    smask = soffs < NS
    counter = row * NS + soffs
    u = tl.rand(20261211, counter)                       # shape [NSB] in [0,1)
    cmp = cdf[None, :] <= u[:, None]                     # [NSB, BLOCK_SIZE]
    cnt = tl.sum(tl.where(cmp, 1.0, 0.0), 1)             # [NSB]
    idx = cnt.to(tl.int32)
    idx = tl.where(idx < IF, idx, IF - 1)
    tl.store(IDX + row * NS + soffs, idx, mask=smask)


# ----------------------------------------------------------------------------
# K3: tiled matmul  C[M,N] = A[M,K] @ B[N,K]^T
# A = input_tensor [M, IF],  B = weight [N, IF]  (B^T supplied by transposed load)
# C = result [M, N]
# ----------------------------------------------------------------------------
@triton.jit
def _matmul_kernel(A, B, C, M, N, K,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]   # (BLOCK_K, BLOCK_N) = B^T tile

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=C.dtype.element_ty)
    for _k in tl.range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        device = input_tensor.device
        IF = self.input_features
        OF = self.output_features
        NS = self.num_samples
        M = input_tensor.shape[0]

        weight = self.weight
        probs = torch.empty((OF, IF), device=device, dtype=weight.dtype)
        idx = torch.empty((OF, NS), device=device, dtype=torch.int32)

        _softmax_row_kernel[(OF,)](weight, probs, IF, BLOCK_SIZE=IF)
        _multinomial_kernel[(OF,)](probs, idx, IF, NS,
                                   BLOCK_SIZE=IF, NSB=triton.next_power_of_2(NS))

        result = torch.empty((M, OF), device=device, dtype=input_tensor.dtype)
        BLOCK_M = min(64, max(16, triton.next_power_of_2(M)))
        BLOCK_N = min(64, max(16, triton.next_power_of_2(OF)))
        BLOCK_K = min(64, max(16, triton.next_power_of_2(IF)))
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(OF, BLOCK_N))
        _matmul_kernel[grid](input_tensor, weight, result, M, OF, IF,
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        return result
