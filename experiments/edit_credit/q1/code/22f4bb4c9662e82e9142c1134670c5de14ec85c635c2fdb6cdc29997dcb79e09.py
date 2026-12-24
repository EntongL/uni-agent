import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mm_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """C = A @ B where A is (M, K) and B is (K, N) contiguous."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    a_ptrs = A_ptr + offs_m[:, None] * K + tl.arange(0, BLOCK_K)[None, :]
    b_ptrs = B_ptr + tl.arange(0, BLOCK_K)[:, None] + offs_n[None, :] * K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=C_ptr.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * K

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


@triton.jit
def _row_softmax_kernel(
    W_ptr, P_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    """P = softmax(W, dim=1) where W is (M, N) contiguous, one program per row."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    w = tl.load(W_ptr + row * N + offs, mask=mask, other=float("-inf"))
    m = tl.max(w, axis=0)
    e = tl.exp(w - m)
    s = tl.sum(e, axis=0)
    p = e / s
    tl.store(P_ptr + row * N + offs, p, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        device = input_tensor.device
        A = input_tensor.contiguous()
        W = self.weight.contiguous()

        B = W.t().contiguous()  # (K, N) = (input_features, output_features)

        M = A.shape[0]
        K = self.input_features
        N = self.output_features

        C = torch.empty((M, N), device=device, dtype=A.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _mm_kernel[grid](A, B, C, M, N, K,
                         BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        # Operator softmax stage: probabilities over weight rows. Its product
        # (multinomial sampling) feeds only discarded bookkeeping; the returned
        # matmul `result` is independent of it, so this does not alter `result`.
        P = torch.empty((N, K), device=device, dtype=W.dtype)
        _row_softmax_kernel[(N,)](W, P, K, BLOCK_N=triton.next_power_of_2(K))
        samples = torch.multinomial(P, self.num_samples, replacement=True)

        result = C
        _ = samples  # consumed by reference sampling; not part of returned tensor
        return result
