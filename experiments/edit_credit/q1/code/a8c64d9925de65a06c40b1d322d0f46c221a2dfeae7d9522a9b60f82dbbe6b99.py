import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr, K, M, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x: [B, K, M, N] float32 contiguous
    # other: [M, N] int64
    # out: [B, M, N] float32
    # computes: (prod over k of int64(x[b,k,m,n])) XOR int64(other[m,n]) -> float32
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

    other_val = tl.load(other_ptr + offs_m * N + offs_n)

    # XOR via logical ops: a ^ b = (a & ~b) | (~a & b)
    xor_val = (acc & (~other_val)) | ((~acc) & other_val)
    out_val = xor_val.to(tl.float32)

    out_ptr_off = out_ptr + b * M * N + offs_m * N + offs_n
    tl.store(out_ptr_off, out_val)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, K, M, N = x.shape
        x = x.contiguous()

        other_i64 = self.other.reshape(M, N).to(torch.int64).contiguous()
        out = torch.empty((B, M, N), device=x.device, dtype=torch.float32)

        BM = 16
        BN = 16
        grid = (B, M // BM, N // BN)
        _prod_xor_kernel[grid](x, other_i64, out, K, M, N,
                               BLOCK_M=BM, BLOCK_N=BN)

        return out
