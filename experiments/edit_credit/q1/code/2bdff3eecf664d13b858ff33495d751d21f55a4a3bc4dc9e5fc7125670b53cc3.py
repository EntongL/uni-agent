import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, OUT,
                        B, H, W, N_HW,
                        S: tl.constexpr,
                        BLOCK_SIZE: tl.constexpr,
                        NPROG: tl.constexpr):
    # grid = (NPROG,) = 256 (fixed, well under the 65535 coreDim limit).
    # Each program tiles a fixed set of (b, h, w) HW-positions via a strided tile
    # loop over NPROG.  The W axis is fully covered in-register by a W-length tile,
    # and pointer math uses separate H, W strides (no flat HW offset, no % HW).
    #
    # S (the reduction dim) is a compile-time constant: torch.std's Bessel factor
    # S/(S-1) is therefore constant-folded at compile time.  On the CANN NPU Triton
    # backend a *runtime* scalar divisor (e.g. xsum / S with S an int arg) can be
    # mis-lowered, so the scalar constants must be tl.constexpr.
    pid = tl.program_id(0)
    ws = tl.arange(0, BLOCK_SIZE)  # full W tile (BLOCK_SIZE == W, a power of two)
    inv_S = 1.0 / S
    bessel = S / (S - 1)  # torch.std default: unbiased (Bessel) variance

    for t in range(pid, N_HW * B, NPROG):
        hw = t % N_HW
        b = t // N_HW
        h = hw // W
        w = hw % W
        base = b * S * N_HW + h * W + w

        # Pass 1: unbiased variance over dim S for this (b, h, w).
        xsum = tl.zeros((BLOCK_SIZE,), tl.float32)
        xsum2 = tl.zeros((BLOCK_SIZE,), tl.float32)
        for s in range(S):
            xs = tl.load(X + base + s * N_HW + ws).to(tl.float32)
            xsum += xs
            xsum2 += xs * xs

        mean = tl.sum(xsum) * inv_S
        m2 = tl.sum(xsum2) * inv_S - mean * mean
        var = m2 * bessel

        # Pass 2: out[b, s, h, w] = x[b, s, h, w] + var
        for s in range(S):
            xs = tl.load(X + base + s * N_HW + ws)
            tl.store(OUT + base + s * N_HW + ws, xs + var.to(xs.dtype))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, S, H, W = x.shape
        N_HW = H * W
        out = torch.empty_like(x)

        # Fixed grid of 256 programs; (b, h, w) positions are tiled inside via
        # tl.num_programs(0).  BLOCK_SIZE == W (a power of two), so the W axis is
        # covered exactly with no masking.  S is passed as a compile-time constant.
        BLOCK_SIZE = triton.next_power_of_2(W)
        NPROG = 256
        _std_addcmul_kernel[(NPROG,)](x, out, B, H, W, N_HW,
                                      S=S, BLOCK_SIZE=BLOCK_SIZE, NPROG=NPROG)
        return out
