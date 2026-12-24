import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     M, K, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, K)

    # Sequential float32 product along dim 1 (exact torch.prod(dim=1) order).
    prod_acc = tl.full((BLOCK_M, BLOCK_N), 1.0, tl.float32)
    for k in tl.static_range(K):
        xv = tl.load(x_ptr + (offs_m[:, None] * K + k) * N + offs_n[None, :])
        prod_acc = prod_acc * xv

    # torch cast to int64 == truncation toward zero (same as .to(tl.int64)).
    xi = prod_acc.to(tl.int64)
    o = tl.load(other_ptr + offs_n).to(tl.int64)

    # Bitwise xor of two int64 tensors via 32-bit halves (this build lacks
    # tl.bitwise_xor / int32 casts).  (a ^ b) == ((a ^ b) & m) | (((a ^ b) >> 32) << 32)
    x = xi ^ o[None, :]
    m = (1 << 32) - 1
    res = (x & m) | (((x >> 32) << 32) & (m << 32))

    out = res.to(tl.float32)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K, H, N = x.shape
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _prod_xor_kernel[grid](
            x, self.other, out,
            M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out


batch_size = 128
input_shape = (batch_size, 3, 64, 64)
other_shape = (1, 64, 64)


def get_inputs():
    return [torch.randn(input_shape)]


def get_init_inputs():
    return [input_shape, other_shape]
