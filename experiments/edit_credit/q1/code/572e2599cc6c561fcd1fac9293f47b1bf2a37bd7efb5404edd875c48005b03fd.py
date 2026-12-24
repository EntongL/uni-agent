import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_log2_kernel(X, OUT, N, max_value, log_base,
                         BLOCK_SIZE: tl.constexpr, NPROG: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    for i in range(NPROG):
        offs = start + i * NPROG * BLOCK_SIZE
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        m = tl.maximum(x, max_value)
        r = tl.log2(m / log_base)
        tl.store(OUT + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = float(max_value)
        self.log_base = float(log_base)

    def forward(self, x):
        n = int(x.numel())
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (256,)
        NPROG = triton.cdiv(n, BLOCK_SIZE * 256)
        _maximum_log2_kernel[grid](x, out, n, self.max_value, self.log_base,
                                   BLOCK_SIZE=BLOCK_SIZE, NPROG=NPROG)
        return out
