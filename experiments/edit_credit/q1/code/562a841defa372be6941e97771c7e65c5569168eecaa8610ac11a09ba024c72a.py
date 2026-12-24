import torch
import triton
import triton.language as tl


@triton.jit
def _abs_cumsum_kernel(Xp, Op,
                       C,          # total columns = 3*256*256
                       I_TOTAL,    # 10 (real rows)
                       BLOCK_I: tl.constexpr,
                       TILE_COLS: tl.constexpr):
    pid = tl.program_id(0)
    col_start = pid * TILE_COLS

    i_idx = tl.arange(0, BLOCK_I)          # 0..BLOCK_I-1 (padded)
    col_idx = col_start + tl.arange(0, TILE_COLS)

    # 2D pointer tile: (BLOCK_I, TILE_COLS)
    # memory offset for x[i, col] = i * C + col   (x viewed as (I, C))
    row_off = i_idx[:, None] * C
    col_off = col_idx[None, :]
    ptrs = Xp + row_off + col_off

    mask_i = i_idx < I_TOTAL
    mask_c = col_idx < C
    mask = mask_i[:, None] & mask_c[None, :]

    vals = tl.load(ptrs, mask=mask, other=0.0)
    vals = tl.abs(vals)
    acc = tl.cumsum(vals, axis=0)

    optrs = Op + row_off + col_off
    tl.store(optrs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (10, 3, 256, 256)
        I = x.shape[0]
        # flatten remaining dims into columns
        rest_shape = x.shape[1:]
        C = 1
        for s in rest_shape:
            C *= s

        x2 = x.reshape(I, C)
        out = torch.empty_like(x2)

        BLOCK_I = triton.next_power_of_2(I)
        TILE_COLS = 32
        # ensure TILE_COLS divides C and programs <= 65535
        # C = 196608, TILE_COLS=32 -> 6144 programs
        grid = (C // TILE_COLS,)

        _abs_cumsum_kernel[grid](
            x2, out,
            C, I,
            BLOCK_I=BLOCK_I,
            TILE_COLS=TILE_COLS,
        )

        return out.reshape(x.shape)
