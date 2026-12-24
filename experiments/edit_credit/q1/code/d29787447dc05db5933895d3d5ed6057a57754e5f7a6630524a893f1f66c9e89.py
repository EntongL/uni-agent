import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(
    x_ptr,
    div_ptr,
    out_ptr,
    N,
    C,
    HW,
    BLOCK_SIZE: tl.constexpr,
    NPROG: tl.constexpr,
):
    # div_ptr has shape (1, C, 1, 1): channel c is at flat index c.
    # x/out have shape (N, C, H, W); for flat linear index t the channel is (t // HW) % C.
    stride_c = HW
    pid = tl.program_id(0)

    for base in range(pid * BLOCK_SIZE, N * C * HW, NPROG * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N * C * HW

        c = (offs // stride_c) % C
        xv = tl.load(x_ptr + offs, mask=mask)
        sig = tl.sigmoid(xv)
        dv = tl.load(div_ptr + c, mask=mask)
        res = sig / dv
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))
        self.N = input_shape[0]
        self.C = input_shape[1]
        self.HW = input_shape[2] * input_shape[3]
        self.BLOCK_SIZE = 1024

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total = self.N * self.C * self.HW
        BLOCK_SIZE = self.BLOCK_SIZE
        nprog = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        _sigmoid_div_kernel[(nprog,)](
            x,
            self.divisor,
            out,
            self.N,
            self.C,
            self.HW,
            BLOCK_SIZE=BLOCK_SIZE,
            NPROG=nprog,
        )
        return out
