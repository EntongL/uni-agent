import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_matmul_kernel(X, OUT,
                           HW, C,
                           BLOCK_P: tl.constexpr,
                           BLOCK_C: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    ch = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = ch < C

    p = tl.arange(0, BLOCK_P)
    pmask = p < HW

    # X layout: (N, C, HW). base offset for channel ch, flat pixel p.
    xbase = X + (pid_n * C + ch[:, None]) * HW + p[None, :]
    total = tl.zeros((BLOCK_C, BLOCK_P), dtype=X.dtype.element_ty)
    for start in range(0, HW, BLOCK_P):
        tile = tl.load(xbase + start, mask=(start + p[None, :] < HW) & cmask[:, None], other=0.0)
        total += tile

    means = (tl.sum(total, axis=1).to(tl.float32) / HW).to(OUT.dtype.element_ty)

    optr = OUT + pid_n * C * C + ch * C
    for j in range(C):
        val = tl.sum(means[:, None] * means[None, :], axis=0)
        tl.store(optr + j, val, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, C), dtype=x.dtype, device=x.device)
        HW = H * W
        BLOCK_P = min(1024, max(1, triton.next_power_of_2(HW)))
        BLOCK_C = min(64, max(1, triton.next_power_of_2(C)))
        grid = (N, triton.cdiv(C, BLOCK_C))
        _avgpool_matmul_kernel[grid](
            x, out, HW, C,
            BLOCK_P=BLOCK_P, BLOCK_C=BLOCK_C,
        )
        return out
