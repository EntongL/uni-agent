import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_kernel(x_ptr, out_ptr,
                      M, N2, OUT_N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x = tl.load(x_ptr + offs_m[:, None] * N2 + offs_n[None, :])
    gate = tl.load(x_ptr + offs_m[:, None] * N2 + (N2 // 2 + offs_n)[None, :])

    sig = tl.sigmoid(gate)
    res = x * sig
    tl.store(out_ptr + offs_m[:, None] * OUT_N + offs_n[None, :], res)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        x = x.contiguous()
        M, N2 = x.shape
        OUT_N = self.index_size
        out = torch.empty((M, OUT_N), dtype=x.dtype, device=x.device)

        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(OUT_N, BLOCK_N))
        _glu_index_kernel[grid](x, out, M, N2, OUT_N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
