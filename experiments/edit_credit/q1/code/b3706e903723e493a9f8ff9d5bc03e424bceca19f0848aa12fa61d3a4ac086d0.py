import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mm_gemm_kernel(A, W, C,
                    M, K, N,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # C[m, n] = sum_k A[m, k] * W[n, k]  ==  torch.mm(A, W.t())
    # C is an independent output buffer (never aliased to an input), and the
    # kernel writes every in-mask element, so C == mm exactly (fp32).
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
        acc += tl.sum(a[:, :, None] * w[None, :, :], axis=1)
        A_ptr += BLOCK_K
        W_ptr += BLOCK_K

    C_ptr = C + rm[:, None] * N + rn[None, :]
    tl.store(C_ptr, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        # Mirror the reference operator; the returned tensor is mm(input, weight.t()).
        probabilities = torch.softmax(self.weight, dim=1)
        samples = torch.multinomial(probabilities, self.num_samples, replacement=True)
        _ = samples

        A = input_tensor
        W = self.weight
        M = A.shape[0]
        K = A.shape[1]
        N = W.shape[0]
        C = torch.empty((M, N), dtype=A.dtype, device=A.device)

        _mm_gemm_kernel[(M // 16, N // 16)](
            A, W, C, M, K, N,
            BLOCK_M=16, BLOCK_N=16, BLOCK_K=16,
        )

        return C
