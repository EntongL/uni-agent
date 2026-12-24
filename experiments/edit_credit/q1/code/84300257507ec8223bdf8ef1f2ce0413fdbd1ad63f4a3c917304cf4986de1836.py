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
    H,
    W,
    BLOCK_SIZE: tl.constexpr,
    NPROG: tl.constexpr,
):
    pid = tl.program_id(0)
    stride_b = C * H * W
    stride_c = H * W
    stride_h = W

    for base in range(pid * BLOCK_SIZE, N * stride_b, NPROG * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N * stride_b

        n = offs // stride_b
        r = offs - n * stride_b
        c = r // stride_c
        r2 = r - c * stride_c
        h = r2 // stride_h
        w = r2 - h * stride_h

        xv = tl.load(x_ptr + offs, mask=mask)
        sig = tl.sigmoid(xv)
        dv = tl.load(div_ptr + c, mask=mask)
        res = sig / dv
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))
        self.C = divisor_shape[1]
        self.H = input_shape[2]
        self.W = input_shape[3]
        self.BLOCK_SIZE = 1024

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[0]
        total = N * self.C * self.H * self.W
        BLOCK_SIZE = self.BLOCK_SIZE
        nprog = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        nprog = min(nprog, 65535)
        _sigmoid_div_kernel[(nprog,)](
            x,
            self.divisor,
            out,
            N,
            self.C,
            self.H,
            self.W,
            BLOCK_SIZE=BLOCK_SIZE,
            NPROG=nprog,
        )
        return out
