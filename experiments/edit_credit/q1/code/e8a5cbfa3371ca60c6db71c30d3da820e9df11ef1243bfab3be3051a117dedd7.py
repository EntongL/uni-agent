import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, OUT,
                        B, S, HW,
                        BLOCK_HW: tl.constexpr,
                        NPROG: tl.constexpr):
    # One program owns one contiguous HW block of BLOCK_HW elements.
    # HW is a multiple of BLOCK_HW, so no masking is required.
    pid = tl.program_id(0)
    base = pid * BLOCK_HW
    offs = base + tl.arange(0, BLOCK_HW)
    xbase = offs % HW  # in-image (h, w) offset within a (b, s) plane

    # Pass 1: Bessel (unbiased) variance over dim S for every element in this block.
    # x[b, s, hw] lives at X + b*S*HW + s*HW + xbase.
    xsum = tl.zeros((BLOCK_HW,), tl.float32)
    xsum2 = tl.zeros((BLOCK_HW,), tl.float32)
    for s in range(S):
        for b in range(B):
            xs = tl.load(X + b * S * HW + s * HW + xbase).to(tl.float32)
            xsum += xs
            xsum2 += xs * xs

    mean = xsum / S
    m2 = xsum2 / S - mean * mean
    var = (m2 * S / (S - 1)).to(tl.float32)

    # Pass 2: out[b, s, hw] = x[b, s, hw] + var[hw]
    for s in range(S):
        for b in range(B):
            xs = tl.load(X + b * S * HW + s * HW + xbase)
            tl.store(OUT + b * S * HW + s * HW + xbase, xs + var.to(xs.dtype))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, S, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)

        # Fixed grid of 256 programs (well under the 65535 coreDim limit).
        # HW is a multiple of BLOCK_HW (256 * 256 = 65536), so no masking needed.
        NPROG = 256
        BLOCK_HW = HW // NPROG
        _std_addcmul_kernel[(NPROG,)](x, out, B, S, HW,
                                      BLOCK_HW=BLOCK_HW, NPROG=NPROG)
        return out
