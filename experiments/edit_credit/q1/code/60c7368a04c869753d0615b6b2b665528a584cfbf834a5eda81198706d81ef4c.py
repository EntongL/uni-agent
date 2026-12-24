import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, OUT, N, reduction_ratio, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    m = float("inf")
    for base in range(0, N, BLOCK_SIZE):
        cur = base + offs
        mask = cur < N
        x = tl.load(X + cur, mask=mask, other=float("inf"))
        m = tl.minimum(m, tl.min(x))
    # global minimum over all elements, then deg2rad and scale
    val = (m * 0.017453292519943295) / reduction_ratio
    tl.store(OUT, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.reshape(-1)
        n = x.numel()
        out = torch.empty((), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        _min_deg2rad_kernel[(1,)](x, out, n, self.reduction_ratio, BLOCK_SIZE=BLOCK_SIZE)
        return out
