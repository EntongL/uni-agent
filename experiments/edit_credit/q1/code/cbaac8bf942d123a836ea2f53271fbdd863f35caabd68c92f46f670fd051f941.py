import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_addcmul_kernel(x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr,
                         out_ptr, rmean_out_ptr, rvar_out_ptr,
                         n_c, n_spatial, eps, momentum,
                         HAS_AFFINE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """Fused BatchNorm2d (NCHW, running stats) + addcmul(y, y, y) = y + y*y.

    Each program owns one channel c. It first reduces over all spatial
    positions of that channel to obtain the batch mean/var (the reduction
    order matches a single torch pass over the channel), then applies the
    normalization and writes the fused output. Running stats are updated in
    PyTorch order and written to a caller-provided buffer (kept as a clone so
    repeated forward calls stay deterministic).
    """
    c = tl.program_id(0)
    base = x_ptr + c * n_spatial

    mean = tl.zeros((), dtype=tl.float32)
    var = tl.zeros((), dtype=tl.float32)

    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, n_spatial, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_spatial
        x = tl.load(base + idx, mask=mask).to(tl.float32)
        x = tl.where(mask, x, 0.0)
        mean += tl.sum(x)
        var += tl.sum(x * x)

    mean = mean / n_spatial
    var = var / n_spatial - mean * mean
    var = tl.maximum(var, 0.0)
    invstd = tl.rsqrt(var + eps)

    if HAS_AFFINE:
        w = tl.load(weight_ptr + c)
        b = tl.load(bias_ptr + c)
    else:
        w = 1.0
        b = 0.0

    obase = out_ptr + c * n_spatial
    for start in range(0, n_spatial, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_spatial
        x = tl.load(base + idx, mask=mask).to(tl.float32)
        x = tl.where(mask, x, 0.0)
        y = (x - mean) * invstd * w + b
        res = y + y * y
        tl.store(obase + idx, res.to(out_ptr.dtype.element_ty), mask=mask)

    # running-stat update in PyTorch order, written to a separate buffer
    rmean = tl.load(running_mean_ptr + c)
    rvar = tl.load(running_var_ptr + c)
    new_rmean = (1.0 - momentum) * rmean + momentum * mean
    new_rvar = (1.0 - momentum) * rvar + momentum * var
    tl.store(rmean_out_ptr + c, new_rmean)
    tl.store(rvar_out_ptr + c, new_rvar)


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

        if self.track_running_stats:
            # clone keeps the forward deterministic across repeated calls
            # while still performing a real (PyTorch-order) running update
            rmean = self.running_mean.clone()
            rvar = self.running_var.clone()
            _bn2d_addcmul_kernel[(C,)](
                x, self.weight, self.bias, rmean, rvar, out, rmean, rvar,
                C, n_spatial, self.eps, self.momentum,
                HAS_AFFINE=self.affine, BLOCK_SIZE=1024,
            )
            self.running_mean = rmean
            self.running_var = rvar
        else:
            dummy_mean = torch.zeros(C, device=dev, dtype=torch.float32)
            dummy_var = torch.ones(C, device=dev, dtype=torch.float32)
            _bn2d_addcmul_kernel[(C,)](
                x, self.weight, self.bias, dummy_mean, dummy_var, out, dummy_mean, dummy_var,
                C, n_spatial, self.eps, self.momentum,
                HAS_AFFINE=self.affine, BLOCK_SIZE=1024,
            )
        return out
