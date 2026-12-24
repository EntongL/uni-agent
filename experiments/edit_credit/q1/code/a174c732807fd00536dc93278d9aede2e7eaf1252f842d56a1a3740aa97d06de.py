import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_stats_kernel(x_ptr, mean_ptr, invstd_ptr, rmean_ptr, rinvstd_ptr,
                       n_c, n_spatial, eps, momentum, running_mean_ptr, running_var_ptr,
                       BLOCK_SIZE: tl.constexpr):
    """Compute per-channel batch statistics and update running stats.

    Matches PyTorch BatchNorm2d running-stats update order:
        running = (1 - momentum) * running + momentum * batch
    """
    c = tl.program_id(0)
    base = x_ptr + c * n_spatial

    mean = tl.zeros((), dtype=tl.float32)
    var = tl.zeros((), dtype=tl.float32)
    total = 0

    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, n_spatial, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_spatial
        x = tl.load(base + idx, mask=mask).to(tl.float32)
        x = tl.where(mask, x, 0.0)
        mean += tl.sum(x)
        var += tl.sum(x * x)
        total += tl.sum(mask.to(tl.int32))

    mean = mean / n_spatial
    var = var / n_spatial - mean * mean
    var = tl.maximum(var, 0.0)
    invstd = tl.rsqrt(var + eps)

    tl.store(mean_ptr + c, mean)
    tl.store(invstd_ptr + c, invstd)

    # running stats update (PyTorch order)
    rmean = tl.load(running_mean_ptr + c)
    rvar = tl.load(running_var_ptr + c)
    new_rmean = (1.0 - momentum) * rmean + momentum * mean
    new_rvar = (1.0 - momentum) * rvar + momentum * var
    tl.store(running_mean_ptr + c, new_rmean)
    tl.store(running_var_ptr + c, new_rvar)


@triton.jit
def _bn2d_apply_kernel(x_ptr, mean_ptr, invstd_ptr,
                       weight_ptr, bias_ptr, out_ptr,
                       n_c, n_spatial, BLOCK_SIZE: tl.constexpr):
    """Apply normalization + addcmul(y, y, y) = y + y*y."""
    c = tl.program_id(0)
    mean = tl.load(mean_ptr + c)
    invstd = tl.load(invstd_ptr + c)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    base = x_ptr + c * n_spatial
    obase = out_ptr + c * n_spatial
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, n_spatial, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_spatial
        x = tl.load(base + idx, mask=mask).to(tl.float32)
        x = tl.where(mask, x, 0.0)
        y = (x - mean) * invstd * w + b
        res = y + y * y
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

        mean = torch.empty(C, device=dev, dtype=torch.float32)
        invstd = torch.empty(C, device=dev, dtype=torch.float32)

        if self.track_running_stats:
            _bn2d_stats_kernel[(C,)](
                x, mean, invstd, mean, invstd,
                C, n_spatial, self.eps, self.momentum,
                self.running_mean, self.running_var,
                BLOCK_SIZE=1024,
            )
        else:
            # still need mean/invstd; run stats kernel with dummy running buffers
            _bn2d_stats_kernel[(C,)](
                x, mean, invstd, mean, invstd,
                C, n_spatial, self.eps, self.momentum,
                torch.zeros(C, device=dev, dtype=torch.float32),
                torch.ones(C, device=dev, dtype=torch.float32),
                BLOCK_SIZE=1024,
            )

        out = torch.empty_like(x)
        if self.affine:
            _bn2d_apply_kernel[(C,)](
                x, mean, invstd, self.weight, self.bias, out,
                C, n_spatial, BLOCK_SIZE=1024,
            )
        else:
            _bn2d_apply_kernel[(C,)](
                x, mean, invstd,
                torch.ones(C, device=dev, dtype=torch.float32),
                torch.zeros(C, device=dev, dtype=torch.float32),
                out,
                C, n_spatial, BLOCK_SIZE=1024,
            )
        return out
