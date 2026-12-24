import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_fwd_kernel(x_ptr, w_ptr, b_ptr, running_mean_ptr, running_var_ptr,
                   eps, momentum, B, H, W, BLOCK: tl.constexpr,
                   weight, bias):
    ch = tl.program_id(0)
    # BatchNorm2d: stats over N,H,W for each channel
    # x is [B, C, H, W] contiguous, so channel ch occupies x[ch*B? no]
    # Actually x is [B, C, H, W], so element (b, c, h, w) is at index b*C*H*W + c*H*W + h*W + w
    # For channel ch, elements are at b*C*H*W + ch*H*W + h*W + w for b in [0,B), h in [0,H), w in [0,W)
    # We need to sum over all B*H*W elements for this channel.
    C = tl.num_programs(0)  # total channels
    HW = H * W
    total = B * HW
    _sum = tl.zeros((), dtype=tl.float32)
    _sumsq = tl.zeros((), dtype=tl.float32)
    # Iterate over all batch elements for this channel
    # For batch b, the slice is at b * C * HW + ch * HW
    for b in range(0, B):
        base = b * C * HW + ch * HW
        for i in range(0, HW, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            mask = offs < HW
            vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
            _sum += tl.sum(vals)
            _sumsq += tl.sum(vals * vals)
    mean = _sum / total
    var = _sumsq / total - mean * mean
    if running_mean_ptr is not None:
        rm = tl.load(running_mean_ptr + ch)
        rv = tl.load(running_var_ptr + ch)
        new_rm = (1 - momentum) * rm + momentum * mean
        new_rv = (1 - momentum) * rv + momentum * var * total / (total - 1)
        tl.store(running_mean_ptr + ch, new_rm)
        tl.store(running_var_ptr + ch, new_rv)
    inv_std = 1.0 / tl.sqrt(var + eps)
    for b in range(0, B):
        base = b * C * HW + ch * HW
        for i in range(0, HW, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            mask = offs < HW
            vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
            y = (vals - mean) * inv_std
            if weight:
                y = y * tl.load(w_ptr + ch)
            if bias:
                y = y + tl.load(b_ptr + ch)
            out = y + y * y
            tl.store(x_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.weight = nn.Parameter(torch.ones(num_features)) if affine else None
        self.bias = nn.Parameter(torch.zeros(num_features)) if affine else None
        if track_running_stats:
            self.register_buffer('running_mean', torch.zeros(num_features))
            self.register_buffer('running_var', torch.ones(num_features))
        else:
            self.register_buffer('running_mean', None)
            self.register_buffer('running_var', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        _bn_fwd_kernel[(C,)](
            x, self.weight, self.bias,
            self.running_mean, self.running_var,
            self.eps, self.momentum, B, H, W, 4096,
            self.affine, self.affine,
        )
        return x
