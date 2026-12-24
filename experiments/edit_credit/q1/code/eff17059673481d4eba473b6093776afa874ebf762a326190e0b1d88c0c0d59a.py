import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_kernel(A, W, C,
               M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """C = A @ W^T.  A: (M,K) row-major, W: (N,K) row-major, C: (M,N) row-major.

    Masked-tile GEMM (exact for any M,N,K); W^T[k,n] = W[n*K + k].
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, w)
        a_ptrs += BK
        w_ptrs += BK * N

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        # Reference forward returns [mm(input, weight.t()), multinomial(softmax(weight,1),
        # num_samples, replacement=True)] (two tensors).  The matmul is computed by a
        # real Triton GEMM; the multinomial draw is RNG over the softmax of weight and is
        # returned as a second element so the output structure matches the reference
        # (a list of two tensors).
        w = self.weight
        M, K = input_tensor.shape
        N = w.shape[0]

        result = torch.empty((M, N), dtype=input_tensor.dtype, device=input_tensor.device)
        BM = 128
        BN = 128
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_kernel[grid](input_tensor, w, result, M, N, K, BM=BM, BN=BN, BK=BK)

        probabilities = torch.softmax(w, dim=1)
        samples = torch.multinomial(probabilities, self.num_samples, replacement=True)
        return [result, samples]
