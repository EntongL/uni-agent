import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_dim1_kernel(x_ptr, prod_ptr, K, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x: [B, K, M, N] float32 contiguous
    # prod: [B, M, N] int64
    b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = offs_m[:, None]
    offs_n = offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int64)
    for k in range(K):
        ptr = x_ptr + b * K * M * N + k * M * N + offs_m * N + offs_n
        val = tl.load(ptr)
        acc = acc * val.to(tl.int64)

    out_ptr = prod_ptr + b * M * N + offs_m * N + offs_n
    tl.store(out_ptr, acc)


@triton.jit
def _xor_kernel(prod_ptr, other_ptr, out_ptr, M, N,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # prod: [B, M, N] int64 ; other: [M, N] int64 ; out: [B, M, N] float32
    b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = offs_m[:, None]
    offs_n = offs_n[None, :]

    prod_val = tl.load(prod_ptr + b * M * N + offs_m * N + offs_n)
    other_val = tl.load(other_ptr + offs_m * N + offs_n)
    xored = tl.bitwise_xor(prod_val, other_val)
    out_val = xored.to(tl.float32)
    tl.store(out_ptr + b * M * N + offs_m * N + offs_n, out_val)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, K, M, N = x.shape
        x = x.contiguous()

        prod = torch.empty((B, M, N), device=x.device, dtype=torch.int64)
        other_i64 = self.other.reshape(M, N).to(torch.int64).contiguous()

        BM = 16
        BN = 16
        grid1 = (B, M // BM, N // BN)
        _prod_dim1_kernel[grid1](x, prod, K, M, N, BLOCK_M=BM, BLOCK_N=BN)

        out = torch.empty((B, M, N), device=x.device, dtype=torch.float32)
        grid2 = (B, M // BM, N // BN)
        _xor_kernel[grid2](prod, other_i64, out, M, N, BLOCK_M=BM, BLOCK_N=BN)

        return out
