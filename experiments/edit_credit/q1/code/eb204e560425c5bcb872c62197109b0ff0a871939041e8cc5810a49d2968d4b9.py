import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, OUT,
                        B, S, H, W, HW,
                        NPROG,
                        BS: tl.constexpr, BW: tl.constexpr):
    pid = tl.program_id(0)
    hw0 = pid * HW
    h = hw0 // W
    w0 = hw0 % W
    ws = tl.arange(0, BW)
    ss = tl.arange(0, BS)
    woff = w0 + ws
    # offset of (h, w0) within one (b, s) plane of size H*W
    plane_off = h * W + w0

    # Pass 1: sample (Bessel) variance over dim S for every (b, h, w).
    # xsum/xsum2 have shape (BS, BW): rows carry S (reduction), cols carry W.
    xsum = tl.zeros((BS, BW), dtype=tl.float32)
    xsum2 = tl.zeros((BS, BW), dtype=tl.float32)
    for b in range(B):
        bbase = X + b * S * HW
        for s in range(S):
            xs = tl.load(bbase + s * HW + plane_off + woff).to(tl.float32)
            xsum += xs[None, :]
            xsum2 += xs[None, :] * xs[None, :]

    mean = xsum / S
    m2 = xsum2 / S - mean * mean
    var2d = m2 * S / (S - 1)  # torch.std default: unbiased (Bessel) variance
    # Reduce S-axis -> per-w variance, shape (BW,).
    var = tl.sum(var2d, axis=0)

    # Pass 2: out[b, s, h, w] = x[b, s, h, w] + var[b, w]
    for b in range(B):
        bbase = X + b * S * HW
        obase = OUT + b * S * HW
        for s in range(S):
            xs = tl.load(bbase + s * HW + plane_off + woff)
            tl.store(obase + s * HW + plane_off + woff, xs + var.to(xs.dtype))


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

        NPROG = 256
        HW_BLOCK = HW // NPROG
        BW = triton.next_power_of_2(HW_BLOCK)
        BS = triton.next_power_of_2(S)
        _std_addcmul_kernel[(NPROG,)](x, out, B, S, H, W, HW, NPROG,
                                      BS=BS, BW=BW)
        return out
