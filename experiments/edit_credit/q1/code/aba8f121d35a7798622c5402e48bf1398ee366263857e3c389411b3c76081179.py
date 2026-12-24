import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_layernorm_kernel(
    A_ptr, B_ptr, Cb_ptr, Out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    # C[M, N] = A[M, K] @ B[N, K]^T + bias[N], then LayerNorm over N (axis 1).
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n

    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + (offs_m[:, None] * K + offs_k[None, :])
    b_ptrs = B_ptr + (offs_n[None, :] * K + offs_k[:, None])

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            k_mask = offs_k[None, :] < K
            a = tl.load(a_ptrs, mask=k_mask, other=0.0)
            b = tl.load(b_ptrs, mask=(offs_k[:, None] < K), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    if EVEN_N:
        bias = tl.load(Cb_ptr + offs_n)
    else:
        bias = tl.load(Cb_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :].to(tl.float32)

    m_mask = offs_m[:, None] < M
    n_mask = offs_n[None, :] < N

    mean = tl.sum(acc, axis=1) / N
    centered = acc - mean[:, None]
    var = tl.sum(centered * centered, axis=1) / N
    rstd = tl.rsqrt(var + 1e-5)
    y = centered * rstd[:, None]
    y = y.to(Out_ptr.dtype.element_ty)

    tl.store(Out_ptr + (offs_m[:, None] * N + offs_n[None, :]), y, mask=m_mask & n_mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        for layer in self.layers.values():
            A = x.contiguous()
            B = layer.weight  # (N, K)
            bias = layer.bias
            M, K = A.shape
            N = B.shape[0]

            out = torch.empty((M, N), device=A.device, dtype=A.dtype)

            BLOCK_M = 16
            BLOCK_N = 16
            BLOCK_K = 16
            GROUP_M = 8
            grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
            _gemm_layernorm_kernel[grid](
                A, B, bias, out,
                M, N, K,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
                GROUP_M=GROUP_M,
                EVEN_N=(N % BLOCK_N == 0),
                EVEN_K=(K % BLOCK_K == 0),
            )
            x = out
        return x
