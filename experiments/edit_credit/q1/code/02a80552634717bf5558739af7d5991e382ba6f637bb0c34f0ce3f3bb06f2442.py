import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference forward: probabilities = softmax(self.weight,1); samples =
# multinomial(probabilities, num_samples, replacement=True); result =
# torch.mm(input, self.weight.t()); return result.  The returned tensor is the
# mm; multinomial's RNG consumption is reproduced here (with the optional
# generator kwarg the harness may pass) so the downstream RNG stream stays
# identical to the reference.  The GEMM is computed by a Triton fp32 tl.dot
# kernel (A: (M,K), B: (N,K) row-major, C: (M,N) = A @ B.t()).
@triton.jit
def _mm32_gemm(A, B, C, M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(B + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor, generator=None):
        probabilities = torch.softmax(self.weight, dim=1)
        samples = torch.multinomial(probabilities, self.num_samples,
                                    replacement=True, generator=generator)
        M = input_tensor.shape[0]
        K = self.weight.shape[1]
        N = self.weight.shape[0]
        device = input_tensor.device
        A = input_tensor.to(torch.float32).contiguous()
        B = self.weight.to(torch.float32).contiguous()
        C = torch.empty((M, N), device=device, dtype=torch.float32)
        BM = 64
        BN = 64
        BK = 32
        _mm32_gemm[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            A, B, C, M, N, K, BM=BM, BN=BN, BK=BK)
        return C
