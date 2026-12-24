import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, S, M, N,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    base = X + rm[:, None] * N + offs_n[None, :]
    mask = (rm[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(base, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=1)
    e = tl.exp(x - x_max[:, None])
    denom = tl.sum(e, axis=1)
    s = e / denom[:, None]
    sbase = S + rm[:, None] * N + offs_n[None, :]
    tl.store(sbase, s, mask=mask)


@triton.jit
def _matmul_kernel(A, B, C,
                   M, N, K,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # C[M, N] = A[M, K] @ B[N, K]^T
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
        amask = mask_m[:, None] & mask_k[None, :]
        bmask = mask_k[:, None] & mask_n[None, :]
        a = tl.load(a_ptrs, mask=amask, other=0.0)
        b = tl.load(b_ptrs, mask=bmask, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    c_ptrs = C + rm[:, None] * N + rn[None, :]
    c_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(c_ptrs, acc, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        K = self.weight.shape[1]
        N = self.weight.shape[0]
        M = input_tensor.shape[0]

        probs = torch.empty((N, K), device=self.weight.device, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(max(1, K))
        _softmax_kernel[(triton.cdiv(M, 1),)](
            self.weight, probs, M, N,
            BLOCK_M=1, BLOCK_N=BLOCK_N,
        )

        result = torch.empty((M, N), device=input_tensor.device, dtype=input_tensor.dtype)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _matmul_kernel[grid](
            input_tensor, self.weight, result,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return result


def get_inputs():
    return [torch.randn(128, 256)]


def get_init_inputs():
    return [256, 128, 10]
