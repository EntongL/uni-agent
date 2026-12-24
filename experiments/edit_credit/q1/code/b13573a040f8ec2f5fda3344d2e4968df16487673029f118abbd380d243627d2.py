import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    x_ptr,
    y_ptr,
    C, H, W,
    HW,        # H * W
    CWH,       # C * W * H
    WT,        # w-tiles per row = W // BLOCK_W
    N_TILE,    # total (b, h, wt) tiles
    NUM_PROG,  # number of programs (tile loop stride)
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # One (b, h, wt) tile per program; no loop body -> no dynamic-loop
    # multi-buffer spill. The only per-program live state is one (C, W_TILE)
    # tile plus a (W_TILE,) accumulator, so on-chip usage stays under the
    # ceiling that overflowed when a load loop was multi-buffered on top of a
    # live 2D tile.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    offs_w = tl.arange(0, BLOCK_W)
    offs_c = tl.arange(0, BLOCK_C)

    t = pid
    while t < N_TILE:
        # t indexes (b, h, wt) with wt fastest
        wt = t % WT
        bh = t // WT
        h = bh % H
        b = bh // H
        w0 = wt * BLOCK_W

        # x[b, c, h, w0 + w] = b*CWH + c*HW + h*W + w0 + w
        xbase = b * CWH + h * W + w0
        ybase = b * HW + h * W + w0

        offs = xbase + offs_c[:, None] * HW + offs_w[None, :]   # (C, W_TILE)
        x2d = tl.load(x_ptr + offs)                             # (C, W_TILE)
        m = tl.max(x2d, 0)                                      # reduce over c -> (W_TILE,)
        m = tl.log2(m)
        tl.store(y_ptr + ybase + offs_w, m)

        t += npg


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        y = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        NUM_PROG = 256
        WT = W // 128                       # 8 w-tiles of 128
        N_TILE = B * H * WT                 # 262144
        BW = 128
        BC = triton.next_power_of_2(C)      # 128

        _max_log2_kernel[(NUM_PROG,)](
            x, y, C, H, W, H * W, C * W * H, WT, N_TILE, NUM_PROG,
            BLOCK_W=BW, BLOCK_C=BC,
        )
        return y
