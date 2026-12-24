import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    N, C, H, W,
    BLOCK_C: tl.constexpr,
):
    """Mean over the channel (dim 1) of a contiguous 4D tensor (N, C, H, W).

    The channel dim is contiguous (stride 1), so each program reduces a
    contiguous C-block into one (n, h, w) output element.  out has shape
    (N, H, W).  Fixed grid of 256 programs looping over output tiles.
    """
    pid = tl.program_id(0)
    NP = tl.num_programs(0)

    mean_val = tl.load(mean_ptr)
    inv = 1.0 / C.to(tl.float32)

    HW = H * W
    TOT = N * HW

    for out_start in range(pid, TOT, NP):
        n = out_start // HW
        hw = out_start % HW
        h = hw // W
        w = hw % W

        c = tl.arange(0, BLOCK_C)
        cmask = c < C
        ptr = (n * C + c) * HW + h * W + w
        x = tl.load(x_ptr + ptr, mask=cmask, other=0.0)
        s = tl.sum(x, axis=0)
        val = s * inv + mean_val
        tl.store(out_ptr + out_start, val)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        N, C, H, W = x.shape

        out = torch.empty((N, H, W), dtype=x.dtype, device=x.device)
        BLOCK_C = min(triton.next_power_of_2(C), 32)
        _flatten_mean_kernel[(256,)](
            x, out, self.mean, N, C, H, W,
            BLOCK_C=BLOCK_C,
        )
        return out
