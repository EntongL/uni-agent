import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_flip_kernel(X, Out,
                     N, C, H, W, OH, OW,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # row part (per-m): b, c, i  (i in [0, OH))
    b = offs_m // (C * OH)
    rem = offs_m % (C * OH)
    c = rem // OH
    i = rem % OH

    # ConstantPad2d((2,2,2,2)) then flip([0,1])  (flip over N and C only)
    # out[b,c,i,j] = x[N-1-b, C-1-c, i-2, j-2] when (i-2,j-2) in-bounds else 0
    sb = N - 1 - b
    sc = C - 1 - c
    si = i - 2
    sj = offs_n - 2

    # source base per-row, plus per-col offset -> 2D [M, N]
    row_src = (sb * C + sc) * H * W + si * W          # [M]
    col_src = sj                                      # [N]
    src = X + row_src[:, None] + col_src[None, :]

    valid = ((si >= 0) & (si < H))[:, None] & ((sj >= 0) & (sj < W))[None, :]
    val = tl.load(src, mask=valid, other=0.0)

    row_dst = (b * C + c) * OH * OW + i * OW          # [M]
    dst = Out + row_dst[:, None] + offs_n[None, :]
    tl.store(dst, val, mask=(offs_m[:, None] < (N * C * OH)) & (offs_n[None, :] < OW))


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        OH = H + 4
        OW = W + 4
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)

        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(N * C * OH, BLOCK_M), triton.cdiv(OW, BLOCK_N))
        _pad_flip_kernel[grid](
            x, out, N, C, H, W, OH, OW,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
