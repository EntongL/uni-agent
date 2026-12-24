import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_stats_kernel(x_ptr, mean_ptr, var_ptr,
                       running_mean_ptr, running_var_ptr,
                       n_c, n_spatial, momentum, HAS_TRACKING: tl.constexpr,
                       BLOCK_SIZE: tl.constexpr):
    """Pass 1 (train mode): per-channel batch stats + running-stat update."""
    c = tl.program_id(0)
    base = x_ptr + c * n_spatial
    mean = tl.zeros((), dtype=tl.float32)
    s2 = tl.zeros((), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, n_spatial, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_spatial
        x = tl.load(base + idx, mask=mask).to(tl.float32)
        x = tl.where(mask, x, 0.0)
        mean += tl.sum(x)
        s2 += tl.sum(x * x)
    mean = mean / n_spatial
    var = s2 / n_spatial - mean * mean
    var = tl.maximum(var, 0.0)

    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)

    if HAS_TRACKING:
        rm = tl.load(running_mean_ptr + c)
        rv = tl.load(running_var_ptr + c)
        tl.store(running_mean_ptr + c, (1.0 - momentum) * rm + momentum * mean)
        tl.store(running_var_ptr + c, (1.0 - momentum) * rv + momentum * var)


@triton.jit
def _bn2d_apply_kernel(x_ptr, mean_ptr, var_ptr, weight_ptr, bias_ptr, out_ptr,
                       n_c, n_spatial, eps, HAS_AFFINE: tl.constexpr,
                       BLOCK_SIZE: tl.constexpr):
    """Pass 2: y = (x - mean) * invstd * w + b ; out = y + y*y (addcmul)."""
    c = tl.program_id(0)
    mean = tl.load(mean_ptr + c)
    var = tl.load(var_ptr + c)
    invstd = 1.0 / tl.sqrt(var + eps)

    if HAS_AFFINE:
        w = tl.load(weight_ptr + c)
        b = tl.load(bias_ptr + c)
    else:
        w = 1.0
        b = 0.0

    base = x_ptr + c * n_spatial
    obase = out_ptr + c * n_spatial
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, n_spatial, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_spatial
        x = tl.load(base + idx, mask=mask).to(tl.float32)
        x = tl.where(mask, x, 0.0)
        xn = (x - mean) * invstd
        y = xn * w + b
        ysq = y * y
        res = y + ysq
        tl.store(obase + idx, res.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

        self.weight = nn.Parameter(torch.ones(num_features)) if affine else None
        self.bias = nn.Parameter(torch.zeros(num_features)) if affine else None
        if track_running_stats:
            self.register_buffer('running_mean', torch.zeros(num_features))
            self.register_buffer('running_var', torch.ones(num_features))
            self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))
        else:
            self.register_buffer('running_mean', None)
            self.register_buffer('running_var', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        n_spatial = H * W
        dev = x.device
        out = torch.empty_like(x)
        mean = torch.empty(C, device=dev, dtype=torch.float32)
        var = torch.empty(C, device=dev, dtype=torch.float32)

        if self.training:
            # train mode: use batch statistics and update running stats in place
            if self.track_running_stats:
                rm = self.running_mean
                rv = self.running_var
                has_tracking = True
            else:
                rm = torch.zeros(C, device=dev, dtype=torch.float32)
                rv = torch.ones(C, device=dev, dtype=torch.float32)
                has_tracking = False
            _bn2d_stats_kernel[(C,)](
                x, mean, var, rm, rv,
                C, n_spatial, self.momentum, HAS_TRACKING=has_tracking,
                BLOCK_SIZE=1024,
            )
        else:
            # eval mode: use the stored running statistics (no batch stats, no update)
            if self.track_running_stats:
                mean = self.running_mean.to(torch.float32)
                var = self.running_var.to(torch.float32)
            else:
                mean = torch.zeros(C, device=dev, dtype=torch.float32)
                var = torch.ones(C, device=dev, dtype=torch.float32)

        _bn2d_apply_kernel[(C,)](
            x, mean, var, self.weight, self.bias, out,
            C, n_spatial, self.eps, HAS_AFFINE=self.affine, BLOCK_SIZE=1024,
        )
        return out
