import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y, M, N, C, R,
                     BLOCK_C: tl.constexpr, BLOCK_R: tl.constexpr):
    # X viewed as (M, N, C) contiguous where M=B*H, N=W, C=channels, R=N*C.
    # Y viewed as (M, N) contiguous.
    # Each program: one M row (b,h) + a tile of R. Reduce over all C.
    pid_m = tl.program_id(0)
    pid_r = tl.program_id(1)
    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = offs_r < R

    base = X + pid_m * R
    # 2D logical (ROWS, BLOCK_C); element (i, j) -> flat index r = i*BLOCK_C + j
    rows = BLOCK_R // BLOCK_C
    offs_j = tl.arange(0, BLOCK_C)
    offs_i = tl.arange(0, rows)
    ridx = offs_i[:, None] * BLOCK_C + offs_j[None, :]  # (rows, BLOCK_C)

    m = tl.full((rows, BLOCK_C), float('-inf'), dtype=tl.float32)
    for c in tl.range(0, C, BLOCK_C):
        cc = c + offs_j
        ptr = base + ridx + cc * R
        x = tl.load(ptr, mask=r_mask[None, :], other=float('-inf')).to(tl.float32)
        m = tl.maximum(m, x)

    out = tl.log2(m)  # (rows, BLOCK_C)

    # store to Y[m, w] where w = r // C ; out_flat[r] = out[r//BLOCK_C, r%BLOCK_C]
    w = offs_r // C
    tl.store(Y + pid_m * N + w, out, mask=r_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        R = W * C
        M = B * H
        y = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        # BLOCK_C divides C (C=128); BLOCK_R = rows*BLOCK_C, power-of-2, divides R
        BLOCK_C = min(C, 32)
        # pick BLOCK_R as largest power-of-2 multiple of BLOCK_C not exceeding R
        # R = W*C = 1024*128 = 131072, power of 2. BLOCK_R = 1024 works (divides R, div by BLOCK_C=32)
        BLOCK_R = 1024
        if BLOCK_R > R:
            BLOCK_R = R
        if BLOCK_R % BLOCK_C != 0:
            BLOCK_R = (BLOCK_R // BLOCK_C) * BLOCK_C

        x3 = x.view(M, W, C)
        y2 = y.view(M, W)
        grid = (M, triton.cdiv(R, BLOCK_R))
        _max_log2_kernel[grid](x3, y2, M, W, C, R,
                               BLOCK_C=BLOCK_C, BLOCK_R=BLOCK_R)
        return y
