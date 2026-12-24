import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    divisor,
    N, C, C0, H, W,
    c1, c2,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for idx in range(pid, total, nprog):
        # Decompose linear index over (N, C, H*W)
        hw = H * W
        b = idx // (C * hw)
        rem = idx - b * (C * hw)
        c = rem // hw
        rem2 = rem - c * hw
        hw_idx = rem2  # linear over H*W

        if c < c1:
            val = tl.load(x_ptr + (b * C0 + c) * hw + hw_idx) / divisor
        elif c < c2:
            val = tl.load(t1_ptr + (c - c1))
        else:
            val = tl.load(t2_ptr + (c - c2))

        tl.store(out_ptr + (b * C + c) * hw + hw_idx, val)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        N, C0, H, W = x.shape
        c1 = C0
        c2 = self.channels - C0
        out = torch.empty((N, self.channels, H, W), dtype=x.dtype, device=x.device)
        total = N * self.channels * H * W
        grid = (256,)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            self.divisor,
            N, self.channels, C0, H, W,
            c1, c2,
            total,
            BLOCK=1,
        )
        return out
