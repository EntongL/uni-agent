import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     C, D,
                     BLOCK_D: tl.constexpr):
    # 3D grid: (N, S, chunk). Each program reduces the full C axis for a
    # (n, s, d) column block and writes log2(max) into out[n, 0, s, d].
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_c = tl.program_id(2)

    d = pid_c * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d < D

    base = x_ptr + pid_n * (C * D) + pid_s * D + d
    xbase = tl.load(base, mask=d_mask, other=float("-inf"))

    acc = tl.max(xbase, 0)

    c = tl.arange(0, C)
    for i in range(1, C):
        xb = tl.load(base + i * D, mask=d_mask, other=float("-inf"))
        acc = tl.maximum(acc, tl.max(xb, 0))

    res = tl.log2(acc)
    obase = out_ptr + pid_n * D + pid_s * D + d
    tl.store(obase, res, mask=d_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, S, D = x.shape
        out = torch.empty((N, 1, S, D), device=x.device, dtype=x.dtype)
        BLOCK_D = 128
        grid = (N, S, triton.cdiv(D, BLOCK_D))
        _max_log2_kernel[grid](x, out, C, D, BLOCK_D=BLOCK_D)
        return out
