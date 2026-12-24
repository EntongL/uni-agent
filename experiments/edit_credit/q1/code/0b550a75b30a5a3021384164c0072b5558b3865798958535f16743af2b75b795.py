import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add_scalar_kernel(x_ptr, out_ptr, p0, p1, p2, p3, p4,
                            M, N,
                            BLOCK_M: tl.constexpr,
                            BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    idx = offs_m[:, None] * N + offs_n[None, :]

    x = tl.load(x_ptr + idx, mask=mask)
    x = tl.math.tanh(x)

    # Add the five scalar params sequentially (each is shape [1]).
    x = x + tl.load(p0)
    x = x + tl.load(p1)
    x = x + tl.load(p2)
    x = x + tl.load(p3)
    x = x + tl.load(p4)

    tl.store(out_ptr + idx, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tanh_add_scalar_kernel[grid](x, out,
                                      self.param_list[0], self.param_list[1],
                                      self.param_list[2], self.param_list[3],
                                      self.param_list[4],
                                      M, N,
                                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
