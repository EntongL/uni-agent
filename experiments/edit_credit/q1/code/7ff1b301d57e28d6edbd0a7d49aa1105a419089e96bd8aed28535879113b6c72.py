import torch
import triton
import triton.language as tl


@triton.jit
def _mm_neg_kernel(A, B, C, M, N, K):
    # Each program computes one output element C[m, n] = -sum_k A[m, k] * B[k, n].
    pid = tl.program_id(0)
    n = pid % N
    m = pid // N

    offs_k = tl.arange(0, K)
    a = tl.load(A + m * K + offs_k)
    b = tl.load(B + offs_k * N + n)
    acc = tl.sum(a * b)
    tl.store(C + m * N + n, -acc)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.weight = torch.nn.Parameter(torch.randn(input_size, hidden_size))

    def forward(self, x):
        x = x.contiguous()
        w = self.weight.contiguous()
        M, K = x.shape
        N = w.shape[1]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        grid = (M * N,)
        _mm_neg_kernel[grid](x, w, out, M, N, K)
        return out
