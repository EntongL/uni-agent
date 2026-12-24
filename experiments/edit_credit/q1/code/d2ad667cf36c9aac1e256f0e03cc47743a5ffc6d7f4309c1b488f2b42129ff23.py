import torch
import triton
import triton.language as tl


@triton.jit
def _min_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    rmin = tl.min(x)
    tl.atomic_min(OUT, rmin)


@triton.jit
def _rad_kernel(SRC, OUT, RATIO, PI_OVER_180):
    val = tl.load(SRC)
    res = (val * PI_OVER_180) / RATIO
    tl.store(OUT, res)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        n_elements = x.numel()

        mn = torch.full(
            (1,),
            float("inf"),
            dtype=x.dtype,
            device=dev,
        )
        BLOCK_SIZE = 1024
        nblocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _min_kernel[(nblocks,)](x, mn, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        rad = torch.empty((), dtype=x.dtype, device=dev)
        ratio = float(self.reduction_ratio)
        pi_over_180 = 3.1415926535897932384626433832795028841971693993751 / 180.0
        _rad_kernel[(1,)](mn, rad, ratio, pi_over_180)
        return rad
