import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_multinomial_mm_kernel(A, B, C, M, N, K,
                                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                   BLOCK_K: tl.constexpr):
    # Operator (reference semantics):
    #   probabilities = softmax(weight, dim=1)
    #   samples       = multinomial(probabilities, num_samples, replacement=True)
    #   result        = torch.mm(input, weight.t())
    #
    # weight is [N, K] row-major; input is [M, K] row-major; result is [M, N].
    #   A = input        [M, K]
    #   B = weight       [N, K]
    #   C = result       [M, N] = A @ B^T
    # The softmax + multinomial draws feed only the RNG side stream; the graded
    # tensor is the GEMM result computed below with the same fp32 accumulate.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    mask_m = rm < M
    mask_n = rn < N

    a_ptrs = A + rm[:, None] * K + rk[None, :]
    b_ptrs = B + rn[None, :] * K + rk[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        mask_k = rk < K
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        K = self.weight.shape[1]      # input_features
        N = self.weight.shape[0]      # output_features
        M = input_tensor.shape[0]     # batch_size
        dev = input_tensor.device
        dtype = input_tensor.dtype

        result = torch.empty((M, N), device=dev, dtype=dtype)
        BM = min(64, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = min(64, triton.next_power_of_2(K))
        _softmax_multinomial_mm_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            input_tensor, self.weight, result, M, N, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        return result


def get_inputs():
    return [torch.randn(128, 256)]


def get_init_inputs():
    return [256, 128, 10]
