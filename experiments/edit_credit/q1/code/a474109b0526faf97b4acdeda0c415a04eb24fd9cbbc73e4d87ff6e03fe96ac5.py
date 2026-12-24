import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Out, N, C, HW, NCHW, BLOCK_C: tl.constexpr):
    # X, Out : [N, C, HW] contiguous, softmax over dim 1 (C)
    # Each program handles a chunk of the N*HW "columns" (each column is a C-vector).
    NUM_PROG = tl.num_programs(0)
    pid = tl.program_id(0)
    stride = tl.cdiv(NCHW, NUM_PROG)
    start = pid * stride
    end = tl.minimum(start + stride, NCHW)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    for col in range(start, end):
        n = col // HW
        hw = col - n * HW
        base = X + n * C * HW + hw
        vals = tl.load(base + offs_c * HW, mask=mask_c, other=float("-inf"))

        # tanh(v) = (exp(2v)-1)/(exp(2v)+1)
        e2 = tl.exp(2.0 * vals)
        t = (e2 - 1.0) / (e2 + 1.0)

        # softmax over C
        m = tl.max(t, 0)
        exp_t = tl.exp(t - m)
        s = tl.sum(exp_t, 0)
        o = exp_t / s

        obase = Out + n * C * HW + hw
        tl.store(obase + offs_c * HW, o, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        NCHW = N * HW
        out = torch.empty_like(x)

        BLOCK_C = triton.next_power_of_2(max(1, C))
        NUM_PROG = 256
        _tanh_softmax_kernel[(NUM_PROG,)](x, out, N, C, HW, NCHW, BLOCK_C=BLOCK_C)
        return out
