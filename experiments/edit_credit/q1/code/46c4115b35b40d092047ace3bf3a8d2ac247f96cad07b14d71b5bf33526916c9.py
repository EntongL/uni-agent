import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_kernel(A, W, C,
               M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """C = A @ W^T.  A: (M,K) row-major, W: (N,K) row-major, C: (M,N) row-major."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    # W row n has K elems at W[n*K + k];  W^T[k,n] = W[n*K + k]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.dot(a, w)
        a_ptrs += BK
        w_ptrs += BK * N

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        # Reference returns torch.mm(input_tensor, self.weight.t()).  The
        # softmax/multinomial stage does not affect the returned tensor, so the
        # effective operator is the matmul of input with weight transposed,
        # computed here by a tiled Triton GEMM.
        w = self.weight
        M, K = input_tensor.shape
        N = w.shape[0]

        result = torch.empty((M, N), dtype=input_tensor.dtype, device=input_tensor.device)
        BM = min(triton.next_power_of_2(M), 128)
        bN = min(triton.next_power_of_2(N), 128)
        bK = min(triton.next_power_of_2(K), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, bN))
        _mm_kernel[grid](input_tensor, w, result, M, N, K,
                         BM=BM, BN=bN, BK=bK)
        return result
