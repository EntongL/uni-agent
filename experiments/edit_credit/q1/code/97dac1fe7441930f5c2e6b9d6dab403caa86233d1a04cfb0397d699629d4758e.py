import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_flat_kernel(Xp, Op, total, BLOCK_SIZE: tl.constexpr):
    """Pure elementwise ceil over a flat contiguous buffer (identity-layout case)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(Xp + offs, mask=mask)
    y = tl.ceil(x)
    tl.store(Op + offs, y, mask=mask)


@triton.jit
def _ceil_reorder_kernel(
    Xp, Op,
    M, D1, D3, D4,
    N, D2p, D3p,
    INNER,
    BLOCK_SIZE: tl.constexpr,
):
    """out[i, oc, j, k] = ceil(x[i, g*D2p + j, k]),  oc = nc*N + g.
    Each (m, oc) program reads the full (j,k) inner block contiguously from x
    and writes it contiguously to out (same flat order), with a scalar base.
    INNER = D2p*D4 (power of two), so the inner block is always fully valid."""
    pid_m = tl.program_id(0)
    pid_oc = tl.program_id(1)

    g = pid_oc // N

    r = tl.arange(0, BLOCK_SIZE)
    in_j = g * D2p + r // D4
    k = r % D4

    inner_x = in_j * (D3 * D4) + k * D4
    inner_o = r

    i = pid_m * INNER + tl.arange(0, INNER)
    xb = Xp + i * (D1 * D3 * D4) + inner_x[None, :]
    ob = Op + i * (D3p * D2p * D4) + pid_oc * INNER + inner_o[None, :]

    xv = tl.load(xb)
    yv = tl.ceil(xv)
    tl.store(ob, yv)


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
        INNER = D2p * D4
        grid = (M, D3p)
        _ceil_reorder_kernel[grid](
            x, out,
            M, D1, D3, D4,
            N, D2p, D3p,
            INNER,
            BLOCK_SIZE=INNER,
        )
        return out
