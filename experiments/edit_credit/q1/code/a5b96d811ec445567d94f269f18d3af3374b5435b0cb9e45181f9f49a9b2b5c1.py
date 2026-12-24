import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add_scalar_kernel(x_ptr, out_ptr, p_ptr,
                            M, N,
                            BLOCK_M: tl.constexpr,
                            BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :])
    x = tl.math.tanh(x)

    # Add the five scalar params sequentially (each is shape [1]).
    x = x + tl.load(p_ptr + 0)
    x = x + tl.load(p_ptr + 1)
    x = x + tl.load(p_ptr + 2)
    x = x + tl.load(p_ptr + 3)
    x = x + tl.load(p_ptr + 4)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], x)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        M, N = x.shape
        p = torch.cat([param.reshape(1) for param in self.param_list]).reshape(-1)
        out = torch.empty_like(x)

        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tanh_add_scalar_kernel[grid](x, out, p, M, N,
                                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
