import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_a(Xp, Op, total, D1, D3, D4, D2p, D3p,
                      BLOCK_SIZE: tl.constexpr):
    """D3==1 identity-layout case: split+cat along dim 1 reconstructs x, so
    out flat == ceil(x flat). Pure elementwise ceil (no reindex)."""
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = idx < total
    xv = tl.load(Xp + idx, mask=m)
    tl.store(Op + idx, tl.ceil(xv), mask=m)


@triton.jit
def _ceil_split_cat_b(Xp, Op, total, D1, D3, D4, D2p, D3p,
                      BLOCK_SIZE: tl.constexpr):
    """General D3>1: out[i, oc, j, k] = ceil(x[i, g*D2p + j, k]),  oc = nc*N + g,
    N = D3p//D3.  Per-element canonical 1D index -> offset via // and %
    (no Python if, no runtime-indexed arange, no dynamic block)."""
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = idx < total

    i = idx // (D3p * D2p * D4)
    oc = (idx // (D2p * D4)) % D3p
    jk = idx % (D2p * D4)
    j = jk // D4
    k = jk % D4
    g = oc // (D3p // D3)

    xo = i * (D1 * D3 * D4) + (g * D2p + j) * (D3 * D4) + k * D4
    oo = i * (D3p * D2p * D4) + oc * (D2p * D4) + j * D4 + k

    xv = tl.load(Xp + xo, mask=m)
    tl.store(Op + oo, tl.ceil(xv), mask=m)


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

        out = torch.empty((M, D3p, D2p, D4), device=x.device, dtype=x.dtype)
        total = M * D3p * D2p * D4

        if D3 == 1:
            grid = (triton.cdiv(total, 1024),)
            _ceil_split_cat_a[grid](x, out, total, D1, D3, D4, D2p, D3p,
                                    BLOCK_SIZE=1024)
        else:
            grid = (triton.cdiv(total, 256),)
            _ceil_split_cat_b[grid](x, out, total, D1, D3, D4, D2p, D3p,
                                    BLOCK_SIZE=256)
        return out
