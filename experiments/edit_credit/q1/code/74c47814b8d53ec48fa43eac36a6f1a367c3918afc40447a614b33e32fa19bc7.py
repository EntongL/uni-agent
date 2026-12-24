import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, M, C, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    row = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    xptr = X + row[:, None] * C + col[None, :]
    x = tl.load(xptr)
    m = tl.max(x, axis=1)
    m = tl.maximum(m, 1e-30)
    r = tl.log2(m)
    optr = OUT + row * C + pid_c * BLOCK_C
    tl.store(optr, r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        BLOCK_M = 32
        BLOCK_C = 64
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(C, BLOCK_C), H * W)
        _max_log2_kernel[grid](x, out, N, C, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C)
        return out
