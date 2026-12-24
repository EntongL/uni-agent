import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_rsqrt_kernel(
    X, OUT,
    C, H, W,
    P,            # patch size (square, == stride)
    HSPAN,        # H // P  (number of patch rows = spatial output extent in h)
    HTILE,        # rows per tile (multiple of P)
    NPT,          # number of h tiles = H // HTILE
):
    nc = tl.program_id(0)
    n = nc // C
    c = nc % C

    # base pointer for channel plane x[n, c, :, :]
    plane = X + (n * C + c).to(tl.int64) * (H * W)

    HT = HTILE  # tile height
    HW = W      # full width loaded each tile

    acc = tl.zeros((P, P), dtype=X.dtype.element_ty)

    for ht in tl.range(NPT):
        h0 = ht * HT
        # dh in [0, HT), w in [0, W)
        dh = tl.arange(0, HT)
        w = tl.arange(0, W)
        h = h0 + dh
        ptrs = plane + h[:, None] * W + w[None, :]
        tile = tl.load(ptrs)  # [HT, W]
        t2 = tile * tile
        # reshape [HT, W] -> [HT//P, P, W//P, P]
        # HT = HSPAN*P rows within tile grouping; here HT multiple of P
        a4 = tl.reshape(t2, (HT // P, P, W // P, P))
        s0 = tl.sum(a4, 0)   # [P, W//P, P]
        s1 = tl.sum(s0, 1)   # [P, P]
        acc += s1

    val = tl.rsqrt(acc + 1e-8)  # [P, P]
    vflat = tl.reshape(val, (P * P,))  # index a*P+b

    mb = tl.arange(0, P * P)
    out_off = (n * (C * P * P) + c * (P * P) + mb).to(tl.int64)
    tl.store(OUT + out_off, vflat)


class ModelNew(nn.Module):
    def __init__(self, patch_size):
        super().__init__()
        if isinstance(patch_size, (tuple, list)):
            self._ph = int(patch_size[0])
            self._pw = int(patch_size[1])
        else:
            self._ph = int(patch_size)
            self._pw = int(patch_size)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        P = self._ph  # square patch == stride per reference usage
        # reference uses kernel_size=stride=patch_size (square). We assume ph==pw==P.
        hs = H // P
        ws = W // P
        # output logical shape [N, C*P*P, 1]; flattened storage [N, C*P*P]
        out = torch.empty((N, C * P * P, 1), device=x.device, dtype=x.dtype)
        outf = out  # view; last dim 1 so linear offset n*(C*P*P) + m

        # tile height: multiple of P, covers H in NPT tiles
        HT = P  # one patch-row band per tile -> NPT = HSPAN
        NPT = H // HT
        grid = (N * C,)
        _unfold_rsqrt_kernel[grid](
            x, outf,
            C, H, W,
            P,
            hs,
            HT,
            NPT,
        )
        return out
