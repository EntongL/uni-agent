import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     M, K, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                     BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # load [M, K, N] tile, sequential product along dim 1 (matches torch prod)
    x = tl.load(x_ptr + (offs_m[:, None, None] * K + offs_k[None, :, None]) * N + offs_n[None, None, :])
    prod = tl.prod(x, axis=1)  # [M, N] float32

    xi = prod.to(tl.int64)
    o = tl.load(other_ptr + offs_n).to(tl.int64)
    r = xi ^ o[None, :]
    out = r.to(tl.float32)

    out_base = offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr + out_base, out)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K, H, N = x.shape
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_K = 3
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _prod_xor_kernel[grid](
            x, self.other, out,
            M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out


batch_size = 128
input_shape = (batch_size, 3, 64, 64)
other_shape = (1, 64, 64)


def get_inputs():
    return [torch.randn(input_shape)]


def get_init_inputs():
    return [input_shape, other_shape]
