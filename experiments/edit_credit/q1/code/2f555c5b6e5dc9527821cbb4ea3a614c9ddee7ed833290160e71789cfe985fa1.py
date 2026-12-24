import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# GEMM implementing the operator's returned value:
#     result = input_tensor @ weight.t()
# i.e. C[m, n] = sum_k A[m, k] * W[n, k]   (A: [M,K], W: [N,K], C: [M,N])
# fp32 tensor-core dot with tl.dot (input_precision="ieee").
# ---------------------------------------------------------------------------
@triton.jit
def _mm_kernel(A, W, C,
               M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = A + rm[:, None] * K + rk[None, :]
    w_ptrs = W + rn[:, None] * K + rk[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(a, tl.trans(w), acc, input_precision="ieee")
        a_ptrs += BK
        w_ptrs += BK
    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        device = input_tensor.device
        w = self.weight
        K = self.input_features
        N = self.output_features
        M = input_tensor.shape[0]

        result = torch.empty((M, N), dtype=torch.float32, device=device)

        BM, BN, BK = 64, 64, 32
        _mm_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            input_tensor, w, result, M, N, K,
            BM=BM, BN=BN, BK=BK, num_warps=4)

        return result


def get_inputs():
    batch_size = 128
    input_features = 256
    return [torch.randn(batch_size, input_features)]


def get_init_inputs():
    return [256, 128, 10]
