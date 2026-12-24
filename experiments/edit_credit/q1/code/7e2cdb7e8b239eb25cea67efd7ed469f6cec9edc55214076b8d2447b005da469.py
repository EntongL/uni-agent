import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add_kernel(
    X,
    P0, P1, P2, P3, P4,
    OUT,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + offs, mask=mask)
    ex = tl.exp(-2.0 * x)
    tanh_x = (1.0 - ex) / (1.0 + ex)

    s0 = tl.load(P0 + 0)
    s1 = tl.load(P1 + 0)
    s2 = tl.load(P2 + 0)
    s3 = tl.load(P3 + 0)
    s4 = tl.load(P4 + 0)

    y = tanh_x + s0 + s1 + s2 + s3 + s4

    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList(
            [nn.Parameter(torch.randn(1)) for _ in range(5)]
        )

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_add_kernel[grid](
            x,
            self.param_list[0], self.param_list[1], self.param_list[2],
            self.param_list[3], self.param_list[4],
            out,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
