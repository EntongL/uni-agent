import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_fwd_kernel(x_ptr, w_ptr, b_ptr, running_mean_ptr, running_var_ptr,
                   eps, momentum, num_channels, H, W, num_tiles,
                   weight, bias):
    # Each program handles one channel. Compute mean/var over H*W, then
    # normalize and apply affine + addcmul, writing result in-place to x_ptr.
    ch = tl.program_id(0)
    # offset within channel: H*W elements
    total = H * W
    # compute sum and sum of squares
    _sum = tl.zeros((), dtype=tl.float32)
    _sumsq = tl.zeros((), dtype=tl.float32)
    BLOCK = 4096
    for i in range(0, total, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(x_ptr + ch * total + offs, mask=mask, other=0.0)
        _sum += tl.sum(vals)
        _sumsq += tl.sum(vals * vals)
    mean = _sum / total
    var = _sumsq / total - mean * mean
    # update running stats
    if running_mean_ptr is not None:
        rm = tl.load(running_mean_ptr + ch)
        rv = tl.load(running_var_ptr + ch)
        new_rm = (1 - momentum) * rm + momentum * mean
        new_rv = (1 - momentum) * rv + momentum * var * total / (total - 1)
        tl.store(running_mean_ptr + ch, new_rm)
        tl.store(running_var_ptr + ch, new_rv)
    inv_std = 1.0 / tl.sqrt(var + eps)
    # normalize and apply affine + addcmul: y = w * bn + b; out = y + y*y
    for i in range(0, total, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(x_ptr + ch * total + offs, mask=mask, other=0.0)
        y = (vals - mean) * inv_std
        if weight:
            y = y * tl.load(w_ptr + ch)
        if bias:
            y = y + tl.load(b_ptr + ch)
        out = y + y * y
        tl.store(x_ptr + ch * total + offs, out, mask=mask)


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
            self.eps, self.momentum, C, H, W, 0,
            self.affine, self.affine,
        )
        return x
