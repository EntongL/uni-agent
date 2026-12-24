import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, N, C, H, W, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    row = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    HW = H * W
    for i in range(HW):
        base = (i * N + row) * C + col
        x = tl.load(X + base)
        m = tl.max(x, axis=1)
        m = tl.maximum(m, 1e-30)
        r = tl.log2(m)
        tl.store(OUT + base, r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        BLOCK_M = 64
        BLOCK_C = 64
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(C, BLOCK_C))
        _max_log2_kernel[grid](x, out, N, C, H, W, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C)
        return out
