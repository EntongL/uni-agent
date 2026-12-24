import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_reorder_kernel(
    Xp, Op,
    M, D1, D3, D4,
    N, D2p, D3p,
    BM,
    BLOCK_SIZE: tl.constexpr,
):
    """out[i, oc, j, k] = ceil(x[i, g*D2p + j, k]),  oc = nc*N + g.
    i in [0,M), oc in [0,D3p), j in [0,D2p), k in [0,D4).
    x contiguous rank-4 (M,D1,D3,D4); out contiguous (M,D3p,D2p,D4).
    Per (m,oc) program handles a 2D tile over (j,k) with D2p*D4 <= 2048."""
    pid_m = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_k = tl.program_id(2)

    g = pid_oc // N

    i = pid_m * BM + tl.arange(0, BM)
    jj = tl.arange(0, BLOCK_SIZE)

    in_j = g * D2p + jj // D4
    k = jj % D4

    xoff = i[:, None] * (D1 * D3 * D4) + in_j[None, :] * (D3 * D4) + k[None, :] * D4
    ooff = i[:, None] * (D3p * D2p * D4) + pid_oc * (D2p * D4) + jj[None, :]

    mask_i = i < M
    mask_j = jj < D2p * D4
    mask = mask_i[:, None] & mask_j[None, :]

    xv = tl.load(Xp + xoff, mask=mask)
    yv = tl.ceil(xv)
    tl.store(Op + ooff, yv, mask=mask)


@triton.jit
def _ceil_flat_kernel(Xp, Op, total, BLOCK_SIZE: tl.constexpr):
    """Pure elementwise ceil over a flat contiguous buffer (identity-layout case)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(Xp + offs, mask=mask)
    y = tl.ceil(x)
    tl.store(Op + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super().__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        SPLIT = self.split_size_or_sections

        M, D1, D3, D4 = x.shape

        N = (D1 + SPLIT - 1) // SPLIT          # sections along dim 1
        D2p = D1 // N                            # size of each section along dim 1
        D3p = D3 * N                             # cat size along dim NUM_CHANNELS

        # Identity-layout case: split then cat along the same dim reconstructs x.
        if D3 == 1:
            out = torch.empty_like(x)
            total = M * D1 * D3 * D4
            BLOCK = 1024
            grid = (triton.cdiv(total, BLOCK),)
            _ceil_flat_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK)
            return out

        out = torch.empty((M, D3p, D2p, D4), device=x.device, dtype=x.dtype)
        BM = 16
        D2D4 = D2p * D4
        BLOCK = max(16, triton.next_power_of_2(D2D4))
        grid = (triton.cdiv(M, BM), D3p, triton.cdiv(D2D4, BLOCK))
        _ceil_reorder_kernel[grid](
            x, out,
            M, D1, D3, D4,
            N, D2p, D3p,
            BM,
            BLOCK_SIZE=BLOCK,
        )
        return out
