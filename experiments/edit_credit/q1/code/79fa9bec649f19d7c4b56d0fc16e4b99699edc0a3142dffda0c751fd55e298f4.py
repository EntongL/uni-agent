import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y, M, N, C, R,
                     BLOCK_C: tl.constexpr, BLOCK_R: tl.constexpr,
                     ROWS: tl.constexpr):
    # X viewed as (M, N, C) contiguous where M=B*H, N=W, C=channels, R=N*C.
    # Y viewed as (M, N) contiguous.
    pid_m = tl.program_id(0)
    pid_r = tl.program_id(1)

    base = X + pid_m * R
    offs_j = tl.arange(0, BLOCK_C)
    offs_i = tl.arange(0, ROWS)
    ridx = offs_i[:, None] * BLOCK_C + offs_j[None, :]  # (ROWS, BLOCK_C)
    rmask2d = ridx < R  # (ROWS, BLOCK_C)

    m = tl.full((ROWS, BLOCK_C), float('-inf'), dtype=tl.float32)
    for c in tl.range(0, C, BLOCK_C):
        cc = c + offs_j
        ptr = base + ridx + cc * R
        x = tl.load(ptr, mask=rmask2d, other=float('-inf')).to(tl.float32)
        m = tl.maximum(m, x)

    out = tl.log2(m)  # (ROWS, BLOCK_C)
    out2d = tl.reshape(out, (ROWS, BLOCK_C))  # (ROWS, BLOCK_C)
    # store to Y[m, w] where w = r // C
    w2d = ridx // C
    tl.store(Y + pid_m * N + w2d, out2d, mask=rmask2d)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        R = W * C
        M = B * H
        y = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        BLOCK_C = min(C, 32)
        BLOCK_R = 1024
        if BLOCK_R > R:
            BLOCK_R = R
        if BLOCK_R % BLOCK_C != 0:
            BLOCK_R = (BLOCK_R // BLOCK_C) * BLOCK_C
        ROWS = BLOCK_R // BLOCK_C

        x3 = x.view(M, W, C)
        y2 = y.view(M, W)
        grid = (M, triton.cdiv(R, BLOCK_R))
        _max_log2_kernel[grid](x3, y2, M, W, C, R,
                               BLOCK_C=BLOCK_C, BLOCK_R=BLOCK_R, ROWS=ROWS)
        return y
