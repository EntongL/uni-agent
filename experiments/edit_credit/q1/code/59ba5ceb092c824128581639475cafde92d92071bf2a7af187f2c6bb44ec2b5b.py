import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_rsqrt_kernel(
    X, OUT,
    C, H,
    P: tl.constexpr,        # square patch size == stride
    W: tl.constexpr,        # width (full row loaded per tile)
    HT: tl.constexpr,       # rows per tile (multiple of P); here == P
    NPT,                    # number of h tiles = H // HT (runtime loop bound ok)
):
    nc = tl.program_id(0)
    n = nc // C
    c = nc % C

    plane = X + (n * C + c).to(tl.int64) * (H * W)

    acc = tl.zeros((P, P), dtype=X.dtype.element_ty)

    dh = tl.arange(0, HT)
    w = tl.arange(0, W)

    for ht in tl.range(NPT):
        h0 = ht * HT
        h = h0 + dh
        ptrs = plane + h[:, None].to(tl.int64) * W + w[None, :]
        tile = tl.load(ptrs)  # [HT, W]
        t2 = tile * tile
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
        P = self._ph
        out = torch.empty((N, C * P * P, 1), device=x.device, dtype=x.dtype)

        HT = P            # one patch-row band per tile
        NPT = H // HT     # == HSPAN

        grid = (N * C,)
        _unfold_rsqrt_kernel[grid](
            x, out,
            C, H,
            P, W, HT,
            NPT,
        )
        return out
