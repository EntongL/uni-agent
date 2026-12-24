import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, numel, C, NUMEL: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    c = tl.full((), C, tl.int32)
    src = (offs + c) % NUMEL
    val = tl.load(X + src)
    tl.store(Y + offs, val)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        y = torch.empty_like(x)
        M, N = x.shape[0], x.shape[1]
        sm = int(self.shift[0])
        sn = int(self.shift[1])
        # out[d]=x[(d-sm)%M,(d-sn)%N]; row-major strides (1,N) =>
        # src_linear = (dst_linear + sm + sn*N) mod numel  ==  roll(x,(sm,sn)).
        C = sm + sn * N
        numel = M * N

        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _roll_kernel[grid](x, y, numel, C, numel, BLOCK=BLOCK)
        return y
