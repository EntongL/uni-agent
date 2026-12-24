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
    # contiguous (B, C, H, W): channel = (offs // spatial) % C
    bc = offs // spatial
    c = bc % num_channels
    a = tl.load(a_ptr + c, mask=mask)
    out = tl.where(t < 0.0, t * a, t)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(num_parameters))
        self.num_parameters = num_parameters

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        spatial = H * W
        total = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _tanh_prelu_fused[grid](x, self.p, out, spatial, C, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
