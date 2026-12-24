import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_fused(x_ptr, a_ptr, out_ptr, spatial, num_channels, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)
    t = tl.math.tanh(x)
    # contiguous (B, C, H, W): channel index = (offs // spatial) % C
    bc = offs // spatial
    c = bc % num_channels
    a = tl.load(a_ptr + c, mask=mask)
    out = tl.where(t < 0.0, t * a, t)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        # Build the same activation module the reference uses so the per-channel
        # slope values are produced by the identical init path (Kaiming uniform).
        self.prelu = nn.PReLU(num_parameters)
        self.register_buffer("slope", self.prelu.weight)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        spatial = H * W
        total = x.numel()
        out = torch.empty_like(x)
        slope = self.slope.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _tanh_prelu_fused[grid](x, slope, out, spatial, C, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
