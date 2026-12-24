import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_glu_ne_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = w_ptr + (offs_n[None, :] * K) + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        acc += tl.dot(x, w)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += b[None, :]

    # GLU: split into two halves of N/2 each
    half = N // 2
    # This block covers columns [pid_n*BLOCK_N, ...). We need both x and gate.
    # Instead compute full linear then apply GLU in a second pass is complex.
    # Simpler: this kernel computes the full linear output into a temp, then a
    # second kernel applies GLU + ne. But to keep single kernel, we handle the
    # pairing by having each program compute a pair of columns.
    # We'll just store the linear result here; GLU+ne done in elementwise kernel.
    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _glu_ne_kernel(
    lin_ptr, out_ptr,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N // 2, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < (N // 2)

    x_ptrs = lin_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    g_ptrs = lin_ptr + (offs_m[:, None] * N) + (N // 2 + offs_n[None, :])

    x = tl.load(x_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    g = tl.load(g_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)

    sig = tl.sigmoid(g)
    result = x * sig
    out = (result != 0).to(tl.int8)

    out_ptrs = out_ptr + (offs_m[:, None] * (N // 2)) + offs_n[None, :]
    tl.store(out_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features * 2)
        self.glu = nn.GLU()

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        M = x.shape[0]
        N = self.out_features * 2
        K = self.in_features

        lin = torch.empty((M, N), device=x.device, dtype=torch.float32)
        out = torch.empty((M, self.out_features), device=x.device, dtype=torch.int8)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 32
        grid1 = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _linear_glu_ne_kernel[grid1](
            x, w, b, lin, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        BLOCK_M2 = 16
        BLOCK_N2 = 64
        grid2 = (triton.cdiv(M, BLOCK_M2) * triton.cdiv(self.out_features, BLOCK_N2),)
        _glu_ne_kernel[grid2](
            lin, out, M, N,
            BLOCK_M=BLOCK_M2, BLOCK_N=BLOCK_N2,
        )

        return out
