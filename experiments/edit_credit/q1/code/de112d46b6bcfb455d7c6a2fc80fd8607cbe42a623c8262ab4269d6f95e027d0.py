import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.maximum(tl.minimum(x, 1.0), 0.0)
    tl.store(OUT + offs, y, mask=mask)


@triton.jit
def _linear_gemm_kernel(X, W, B, OUT,
                        M, N, K,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                        BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M

    a_ptrs = X + (offs_m[:, None] * K + offs_k[None, :])
    # W is [N, K] (nn.Linear weight), y = x @ W^T
    b_ptrs = W + (offs_n[None, :] * K + offs_k[:, None])

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    bias = tl.load(B + offs_n)
    acc += bias[None, :]

    c_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = 1.0 / (in_features ** 0.5)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        B, K = x.shape
        N = self.out_features

        xh = torch.empty_like(x)
        n_elements = x.numel()
        HS_BLOCK = 1024
        _hardtanh_kernel[(triton.cdiv(n_elements, HS_BLOCK),)](x, xh, n_elements, BLOCK_SIZE=HS_BLOCK)

        out = torch.empty((B, N), dtype=x.dtype, device=x.device)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        GROUP_M = 8
        grid = (triton.cdiv(B, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _linear_gemm_kernel[grid](xh, self.weight, self.bias, out,
                                  B, N, K,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                                  BLOCK_K=BLOCK_K, GROUP_M=GROUP_M)
        return out
