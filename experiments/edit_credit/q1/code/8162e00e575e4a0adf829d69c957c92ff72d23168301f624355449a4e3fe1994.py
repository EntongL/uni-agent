import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_tile(x_ptr, out_ptr, N, C, H, D,
                   NPROG, HD,
                   BLOCK_D: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    offs_c = tl.arange(0, BLOCK_C)
    mask_d = offs_d < D

    base = x_ptr + pid * D + offs_d[None, :]
    stride = C * D
    out_row = pid * D + offs_d

    for r in range(0, N * H, NPROG):
        row = r + pid
        h = row // D
        n = row // HD
        m = tl.full((BLOCK_D,), float('-inf'), dtype=tl.float32)
        for c in range(0, C, BLOCK_C):
            cur_c = c + offs_c
            mask = (cur_c[:, None] < C) & mask_d[None, :]
            vals = tl.load(base + (n * HD + h * D) * stride
                           + stride * cur_c[:, None],
                           mask=mask, other=float('-inf'))
            m = tl.maximum(m, tl.max(vals, axis=0))
        y = tl.log2(m)
        tl.store(out_ptr + n * HD * D + h * D + offs_d, y, mask=mask_d)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, D = x.shape
        out = torch.empty((N, 1, H, D), device=x.device, dtype=x.dtype)

        NPROG = 256
        NHD = N * H * D
        BLOCK_D = min(triton.next_power_of_2(D), NHD // NPROG)
        while NHD // (NPROG * BLOCK_D) < N * H:
            BLOCK_D = BLOCK_D // 2
        BLOCK_C = min(triton.next_power_of_2(C), 128)

        _max_log2_tile[(NPROG,)](x, out, N, C, H, D, NPROG, N * H * D,
                                 BLOCK_D=BLOCK_D, BLOCK_C=BLOCK_C)
        return out
