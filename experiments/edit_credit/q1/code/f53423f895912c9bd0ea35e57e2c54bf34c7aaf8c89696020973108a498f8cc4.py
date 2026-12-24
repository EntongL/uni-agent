import torch
import triton
import triton.language as tl


@triton.jit
def _padflip_kernel(X, OUT, value,
                    B, C, H, W, OH, OW,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    ob = pid // (C * OH * OW)
    rem = pid % (C * OH * OW)
    oc = rem // (OH * OW)
    rem2 = rem % (OH * OW)
    oh = rem2 // OW
    iw = rem2 % OW

    ib = B - 1 - ob
    ic = C - 1 - oc
    ih = oh - 2

    # parity of (ob + oc): even -> use (ib, ic); odd -> use (B-ib, C-ic)
    s = (ob + oc) & 1
    sB = (s * (B - 1) - s) + ib
    sC = (s * (C - 1) - s) + ic

    valid = (ih >= 0) & (ih < H)

    offs = tl.arange(0, BLOCK_SIZE)
    base = ((sB * C + sC) * H + ih) * W
    ptr = X + base + iw + offs
    m = valid & (iw + offs < W)
    v = tl.load(ptr, mask=m, other=0.0)
    v = tl.where(valid, v, value)
    optr = OUT + (((ob * C + oc) * OH + oh) * OW + iw + offs)
    tl.store(optr, v, mask=(iw + offs < OW))


class ModelNew(torch.nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        pad = 2
        OH = H + 2 * pad
        OW = W + 2 * pad
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        while BLOCK_SIZE < OW:
            BLOCK_SIZE *= 2
        total = B * C * OH * (OW // BLOCK_SIZE)
        _padflip_kernel[(total,)](
            x, out, self.padding_value,
            B, C, H, W, OH, OW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
