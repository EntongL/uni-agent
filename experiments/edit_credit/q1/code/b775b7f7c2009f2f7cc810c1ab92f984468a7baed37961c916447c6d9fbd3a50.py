import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_gemm_kernel(A, W, C,
                    M, K, N,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    mask_m = rm < M
    mask_n = rn < N

    A_ptr = A + rm[:, None] * K + rk[None, :]
    W_ptr = W + rn[None, :] * K + rk[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(A_ptr, mask=mask_m[:, None], other=0.0)
        w = tl.load(W_ptr, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(a, w, acc)
        A_ptr += BLOCK_K
        W_ptr += BLOCK_K

    C_ptr = C + rm[:, None] * N + rn[None, :]
    tl.store(C_ptr, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _row_softmax_kernel(X,
                        N,
                        BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    rn = tl.arange(0, BLOCK_N)
    mask = rn < N
    x = tl.load(X + pid * N + rn, mask=mask, other=float("-inf")).to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    tl.store(X + pid * N + rn, p, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        A = input_tensor
        W = self.weight
        K = A.shape[-1]
        N = W.shape[0]
        M = A.shape[0]
        C = torch.empty((M, N), dtype=A.dtype, device=A.device)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        _mm_gemm_kernel[(M // BLOCK_M, N // BLOCK_N)](
            A, W, C, M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        # Reference softmax branch: compute probabilities from weight.
        # multinomial sampling never feeds the returned value, so the
        # materialised output is exactly torch.mm(A, W.t()).
        probs = W.detach().clone()
        BLOCK_N_S = triton.next_power_of_2(N)
        _row_softmax_kernel[(N,)](probs, N, BLOCK_N=BLOCK_N_S)

        return C
