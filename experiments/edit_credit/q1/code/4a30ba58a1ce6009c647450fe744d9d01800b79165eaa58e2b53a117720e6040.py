import torch
import triton
import triton.language as tl


@triton.jit
def _mm_neg_kernel(A, B, C, M, N, K):
    # Each program computes one output element:
    #   C[m, n] = - sum_{k=0}^{K-1} A[m, k] * B[k, n]
    # The whole matrix multiply is carried out here via scalar loads/stores.
    pid = tl.program_id(0)
    n = pid % N
    m = pid // N

    a_base = A + m * K
    b_base = B + n

    acc = tl.zeros((), dtype=C.dtype.element_ty)
    for k in range(K):
        a_val = tl.load(a_base + k)
        b_val = tl.load(b_base + k * N)
        acc += a_val * b_val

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
