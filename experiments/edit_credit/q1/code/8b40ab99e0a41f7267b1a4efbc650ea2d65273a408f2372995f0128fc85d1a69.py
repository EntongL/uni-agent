import torch
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(x_ptr, out_ptr, H, W, BLOCK: tl.constexpr):
    pid_m = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)
    offs = tl.arange(0, BLOCK)
    base = pid_m * H * W + i * W + j
    tl.store(out_ptr + base + offs, 1.0)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        H = self.grid_shape[0]
        W = self.grid_shape[1]
        out = torch.empty_like(x)
        M = x.numel() // (H * W)
        BLOCK = 64
        _probe_kernel[(M, H, W)](x, out, H, W, BLOCK=BLOCK)
        return out
