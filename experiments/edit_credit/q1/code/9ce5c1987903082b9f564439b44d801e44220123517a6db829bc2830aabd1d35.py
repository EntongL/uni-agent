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
    #
    # Mirrors the reference operator:
    #   p_f = torch.prod(x, dim=1)                 # fp32 reduction over dim=1
    #   out = (int64(p_f) ^ int64(other)).to(fp32)
    #
    # The dim=1 product is accumulated as a faithful fp32 serial accumulation
    # over k (each step is a single fp32 multiply, exactly as a serial fp32
    # torch.prod would round), so every fp32 rounding matches the reference.
    # The int64 cast of the product and the int64 cast of `other` are exact.
    # XOR is emulated with logical ops (a^b = (a&~b)|(~a&b)).
    b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = offs_m[:, None]
    offs_n = offs_n[None, :]

    base = x_ptr + b * K * M * N
    acc = tl.load(base + 0 * M * N + offs_m * N + offs_n)   # fp32
    for k in tl.static_range(1, K):
        val = tl.load(base + k * M * N + offs_m * N + offs_n)
        acc = acc * val                                     # fp32 rounding per step

    prod_i64 = acc.to(tl.int64)                             # exact int64 cast of fp32 value
    other_val = tl.load(other_ptr + offs_m * N + offs_n)

    xor_val = (prod_i64 & (~other_val)) | ((~prod_i64) & other_val)
    out_val = xor_val.to(tl.float32)

    tl.store(out_ptr + b * M * N + offs_m * N + offs_n, out_val)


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
