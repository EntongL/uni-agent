import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, OUT, n_elements, RATIO, PI_OVER_180, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    loop_mask = offs < n_elements
    x = tl.load(X + offs, mask=loop_mask, other=float("inf"))
    rmin = tl.min(x)
    res = (rmin * PI_OVER_180) / RATIO
    if tl.program_id(0) == 0:
        tl.store(OUT, res)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        n_elements = x.numel()

        out = torch.empty((), dtype=x.dtype, device=dev)
        ratio = float(self.reduction_ratio)
        pi_over_180 = 3.1415926535897932384626433832795028841971693993751 / 180.0
        _min_deg2rad_kernel[(1,)](x, out, n_elements, ratio, pi_over_180, BLOCK_SIZE=128)
        return out
