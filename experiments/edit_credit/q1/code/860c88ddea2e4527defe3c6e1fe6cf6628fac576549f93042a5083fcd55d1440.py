import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, OUT,
                        HW, total,
                        S: tl.constexpr,
                        NPROG: tl.constexpr,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base_off = pid * BLOCK_SIZE

    # Pass 1: sample (Bessel) variance over dim S for each element.
    # Accumulators have shape (S, BLOCK_SIZE): axis 0 carries S (reduced),
    # axis 1 the per-element position. Both reduce to scalars at the end.
    xsum = tl.zeros((S, BLOCK_SIZE), dtype=tl.float32)
    xsum2 = tl.zeros((S, BLOCK_SIZE), dtype=tl.float32)
    for off in tl.range(base_off, total, NPROG * BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        b = offs // HW
        hw = offs % HW
        for s in tl.static_range(S):
            xs = tl.load(X + b * S * HW + s * HW + hw).to(tl.float32)
            xsum += xs[None, :]
            xsum2 += xs[None, :] * xs[None, :]

    mean = tl.sum(xsum, axis=0) / S
    mean2 = tl.sum(xsum2, axis=0) / S
    m2 = mean2 - mean * mean
    var = m2 * S / (S - 1)  # torch.std default: unbiased (Bessel) variance

    # Pass 2: out[off] = x[off] + var[off]
    for off in tl.range(base_off, total, NPROG * BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        b = offs // HW
        hw = offs % HW
        for s in tl.static_range(S):
            xx = tl.load(X + b * S * HW + s * HW + hw)
            tl.store(OUT + b * S * HW + s * HW + hw, xx + var.to(xx.dtype))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, S, H, W = x.shape
        HW = H * W
        total = B * S * HW
        out = torch.empty_like(x)

        NPROG = 256
        BLOCK_SIZE = 1024
        _std_addcmul_kernel[(NPROG,)](x, out, HW, total, S, NPROG,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
