import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (PyTorch nn.SELU)
_SCALE = 1.0507009873554804934193349852946
_ALPHA = 1.6732632423543772840178617166047
_BETA = 0.0


@triton.jit
def _selu_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask)
    pos = x > 0.0
    # y = scale * (pos ? x : alpha * exp(x) - beta)
    y = tl.where(pos, x, _ALPHA * tl.exp(x) - _BETA)
    y = _SCALE * y
    tl.store(y_ptr + offset, y, mask=mask)


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, y_ptr,
                   M, N, K,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # x: [M, K], w: [N, K] (row-major, nn.Linear weight), b: [N]
    # y[m, n] = sum_k x[m, k] * w[n, k] + b[n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    for _ in range(0, K, BLOCK_K):
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        w_tile = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(x_tile, w_tile)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b_tile = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc += b_tile[None, :].to(tl.float32)

    y_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _hardsigmoid_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    # hardsigmoid(x) = clamp(x/6 + 0.5, 0, 1)
    pid = tl.program_id(0)
    offset = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask).to(tl.float32)
    h = tl.minimum(tl.maximum(x / 6.0 + 0.5, 0.0), 1.0)
    y = x * h
    tl.store(y_ptr + offset, y.to(y_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Mirror reference parameter shapes / init for compatibility.
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = 1.0 / (in_features ** 0.5)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features

        # Step 1: SELU
        selu_out = torch.empty_like(x)
        n = M * K
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _selu_kernel[grid](x, selu_out, n, BLOCK=BLOCK)

        # Step 2: Linear (GEMM)
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_kernel[grid](selu_out, self.weight, self.bias, y,
                             M, N, K,
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        # Step 3: hard_swish = x * hardsigmoid(x)
        out = torch.empty_like(y)
        ny = M * N
        BLOCK2 = 1024
        grid2 = (triton.cdiv(ny, BLOCK2),)
        _hardsigmoid_kernel[grid2](y, out, ny, BLOCK=BLOCK2)

        return out
