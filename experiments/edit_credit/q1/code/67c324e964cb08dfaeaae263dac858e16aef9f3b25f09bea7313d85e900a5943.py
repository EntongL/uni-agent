import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    X, OUT,
    B, C, H, W,
    H2, W2,
    PT, PL,
    n_rows,
    BLOCK: tl.constexpr,
):
    # one program per (b, c, h2) row; tile over the padded width axis.
    pid = tl.program_id(0)
    NPG = tl.num_programs(0)

    h2 = pid % H2
    bc = pid // H2
    b = bc // C
    c = bc % C

    w2 = tl.arange(0, BLOCK)
    wmask = w2 < W2

    src_h = h2 - PT
    src_w = w2 - PL
    valid = wmask & (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

    # x is contiguous (B, C, H, W)
    in_off = ((b * C + c) * H + src_h) * W + src_w
    xv = tl.load(X + in_off, mask=valid, other=0.0)
    # torch.sign(x): x>0 -> 1, x<0 -> -1, x==0 -> 0
    sgn = (xv > 0).to(xv.dtype) - (xv < 0).to(xv.dtype)
    val = tl.where(valid, sgn, 0.0)

    out_off = ((b * C + c) * H2 + h2) * W2 + w2
    tl.store(OUT + out_off, val, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        # F.pad(x, value) with value=(top, bottom, left, right) for a 4D tensor.
        self.PT = int(value[0])
        self.PB = int(value[1])
        self.PL = int(value[2])
        self.PR = int(value[3])

    def forward(self, x):
        B, C, H, W = x.shape
        PT, PB, PL, PR = self.PT, self.PB, self.PL, self.PR
        H2 = H + PT + PB
        W2 = W + PL + PR
        out = torch.empty((B, C, H2, W2), dtype=x.dtype, device=x.device)
        BLOCK = 128
        n_rows = B * C * H2
        G = min(65535, n_rows)
        _pad_sign_kernel[(G,)](
            x, out,
            B, C, H, W,
            H2, W2,
            PT, PL,
            n_rows,
            BLOCK=BLOCK,
        )
        return out


if __name__ == "__main__":
    import torch.nn.functional as F

    def ref(x, value):
        x = F.pad(x, value)
        x = torch.sign(x)
        return x

    def check(shape, value, dtype):
        x = torch.randn(*shape, dtype=dtype)
        m = ModelNew(value)
        out = m(x)
        e = ref(x, value)
        ok = torch.allclose(out, e)
        print(shape, value, dtype, ok, out.shape, e.shape)
        return ok

    allok = True
    for shape in [(32, 64, 128, 128), (2, 3, 5, 7), (1, 1, 4, 4), (3, 2, 6, 5), (2, 2, 1, 1), (1, 1, 1, 1)]:
        for value in [(1, 2, 1, 2), (0, 0, 0, 0), (2, 3, 4, 5), (1, 1, 1, 1)]:
            allok = allok and check(shape, value, torch.float32)
    # sign(0)/sign(+x)/sign(-x) semantics
    x = torch.zeros(2, 2, 3, 3)
    x[0, 0, 0, 0] = 1.0
    x[0, 0, 0, 1] = -1.0
    m = ModelNew((1, 1, 1, 1))
    out = m(x)
    e = ref(x, (1, 1, 1, 1))
    allok = allok and torch.allclose(out, e)
    print("zero-sign ok", torch.allclose(out, e))
    print("ALL", allok)
