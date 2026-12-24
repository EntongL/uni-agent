import torch
import triton
import triton.language as tl


@triton.jit
def _abs_cumsum_kernel(Xp, Op,
                       si, sj, sk, sl,   # strides of x (i,j,k,l)
                       L,                # size of l dim (256)
                       I_TOTAL,          # 10 real rows
                       BLOCK_I: tl.constexpr,
                       BL: tl.constexpr):
    pid_l = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_j = tl.program_id(2)

    i_idx = tl.arange(0, BLOCK_I)            # padded rows
    l_idx = pid_l * BL + tl.arange(0, BL)    # contiguous l within block

    # base offset for (j=pid_j, k=pid_k)
    base = pid_j.to(tl.int64) * sj + pid_k.to(tl.int64) * sk
    # 2D tile (BLOCK_I, BL): offset = i*si + base + l*sl
    off = (i_idx.to(tl.int64)[:, None] * si) + base + (l_idx.to(tl.int64)[None, :] * sl)
    ptrs = Xp + off

    mask_i = i_idx < I_TOTAL
    mask_l = l_idx < L
    mask = mask_i[:, None] & mask_l[None, :]

    vals = tl.load(ptrs, mask=mask, other=0.0)
    vals = tl.abs(vals)
    acc = tl.cumsum(vals, axis=0)

    optrs = Op + off
    tl.store(optrs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (I, J, K, L) = (10, 3, 256, 256), contiguous row-major
        shp = list(x.shape)
        I = shp[0]
        L = shp[-1]
        # strides in elements
        si = x.stride(0)
        sj = x.stride(1)
        sk = x.stride(2)
        sl = x.stride(3)

        out = torch.empty_like(x)

        BLOCK_I = triton.next_power_of_2(I)
        BL = 128
        L_BLOCKS = triton.cdiv(L, BL)
        # grid axes: (l_blocks, K, J)
        K = shp[2]
        J = shp[1]
        grid = (L_BLOCKS, K, J)

        _abs_cumsum_kernel[grid](
            x, out,
            si, sj, sk, sl,
            L, I,
            BLOCK_I=BLOCK_I,
            BL=BL,
        )
        return out
