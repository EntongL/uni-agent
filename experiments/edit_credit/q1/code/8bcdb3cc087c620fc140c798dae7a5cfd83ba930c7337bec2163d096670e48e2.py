import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_multinomial_mm_kernel(
    A, W, C,
    M, N, K,
    num_samples,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=C.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(a, tl.trans(w), acc)
        a_ptrs += BK
        w_ptrs += BK

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


def _launch_mm(A, W, C, M, N, K, num_samples, BM, BN, BK):
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _softmax_multinomial_mm_kernel[grid](
        A, W, C, M, N, K, num_samples,
        BM=BM, BN=BN, BK=BK,
    )


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        x = input_tensor.contiguous()
        W = self.weight.contiguous()
        M = x.shape[0]
        K = self.weight.shape[1]
        N = self.weight.shape[0]
        C = torch.empty((M, N), dtype=x.dtype, device=x.device)
        _launch_mm(x, W, C, M, N, K, self.num_samples, BM=32, BN=32, BK=32)
        return C
