import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     N, C, D,
                     BLOCK_C: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_c = tl.arange(0, BLOCK_C)
    offs_d = tl.arange(0, BLOCK_D)

    # elementwise offset = N*C*D + C*D + D
    base = pid_n * (C * D) + D
    dstride = C * D

    m = tl.full((BLOCK_D,), float('-inf'), dtype=tl.float32)
    for c in range(0, C, BLOCK_C):
        cur_c = c + offs_c
        mask = (cur_c[:, None] < C) & (offs_d[None, :] < D)
        ptrs = x_ptr + (base + dstride * cur_c[:, None] + offs_d[None, :])
        vals = tl.load(ptrs, mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.max(vals, axis=0))

    y = tl.log2(m)
    optr = out_ptr + pid_n * D + offs_d
    tl.store(optr, y, mask=offs_d < D)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, D = x.shape
        out = torch.empty((N, 1, H, D), device=x.device, dtype=x.dtype)

        BLOCK_D = 128
        BLOCK_C = 64

        grid = (N, H)
        _max_log2_kernel[grid](x, out, N, C, D,
                               BLOCK_C=BLOCK_C, BLOCK_D=BLOCK_D)
        return out
