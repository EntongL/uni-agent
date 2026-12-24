import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addcmul_kernel(y_ptr, o_ptr, N, BLOCK: tl.constexpr):
    # out = y + y*y  (torch.addcmul(y, y, y))
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for i in range(pid * BLOCK, N, step):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < N
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(o_ptr + offs, y + y * y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        # BatchNorm2d defaults: weight=1, bias=0, running_mean=0, running_var=1.
        # Shape affine params as (1, C, 1, 1) so they broadcast over (N, C, H, W).
        self.register_buffer("weight", torch.ones(1, num_features, 1, 1))
        self.register_buffer("bias", torch.zeros(1, num_features, 1, 1))
        self.register_buffer("running_mean", torch.zeros(1, num_features, 1, 1))
        self.register_buffer("running_var", torch.ones(1, num_features, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # BatchNorm2d (affine w=1, b=0) then addcmul(y, y, y) = y + y*y.
        mean = x.mean(dim=(0, 2, 3), keepdim=True)
        var = x.var(dim=(0, 2, 3), unbiased=False, keepdim=True)
        y = (x - mean) * self.weight * torch.rsqrt(var + self.eps) + self.bias
        out = torch.empty_like(y)
        N = y.numel()
        _addcmul_kernel[(256,)](y, out, N, BLOCK=1024)
        return out
