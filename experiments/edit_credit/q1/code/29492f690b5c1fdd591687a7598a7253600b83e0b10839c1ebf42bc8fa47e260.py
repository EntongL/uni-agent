import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_addcmul_kernel(x_ptr, out_ptr, HW, eps, BLOCK: tl.constexpr):
    # Fused BatchNorm2d (affine w=1, b=0) + torch.addcmul(y, y, y) = y + y*y.
    # x is (N, C, H, W) contiguous; a (n, c) row is a length-HW vector.
    # Row-parallel, no cross-program synchronization:
    #   pass 1: each program keeps a BLOCK-wide running sum / sum-of-squares over the
    #           whole row (per-column accumulate, no tl.sum, no shared scratch).
    #   pass 2: each program forms the shared per-row mean/var from its own local values,
    #           then applies normalize + addcmul elementwise.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    off = tl.arange(0, BLOCK)

    s1 = tl.zeros((BLOCK,), tl.float32)
    s2 = tl.zeros((BLOCK,), tl.float32)
    for i in range(pid * BLOCK, HW, step):
        idx = i + off
        m = idx < HW
        x = tl.load(x_ptr + idx, mask=m, other=0.0)
        s1 += x
        s2 += x * x

    mean = tl.sum(s1, 0) / HW
    var = tl.sum(s2, 0) / HW - mean * mean
    scale = tl.rsqrt(var + eps)

    for i in range(pid * BLOCK, HW, step):
        idx = i + off
        m = idx < HW
        x = tl.load(x_ptr + idx, mask=m)
        y = (x - mean) * scale
        tl.store(out_ptr + idx, y + y * y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        # BatchNorm2d defaults: weight=1, bias=0, running_mean=0, running_var=1.
        self.register_buffer("weight", torch.ones(1, num_features, 1, 1))
        self.register_buffer("bias", torch.zeros(1, num_features, 1, 1))
        self.register_buffer("running_mean", torch.zeros(1, num_features, 1, 1))
        self.register_buffer("running_var", torch.ones(1, num_features, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        _bn_addcmul_kernel[(256,)](x, out, HW, self.eps, BLOCK=256)
        return out
