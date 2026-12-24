import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_fused_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                       running_mean_ptr, running_var_ptr,
                       n_c, n_spatial, eps, momentum,
                       IS_TRAIN: tl.constexpr, HAS_TRACKING: tl.constexpr,
                       HAS_AFFINE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """Single fused kernel: one program per channel.

    Phase A reduces the whole channel to (mean, var).
    Phase B normalizes and writes addcmul(y, y, y) = y + y*y.
    Channels are independent, so no cross-program communication is needed.
    """
    c = tl.program_id(0)
    base = x_ptr + c * n_spatial
    obase = out_ptr + c * n_spatial

    offs = tl.arange(0, BLOCK_SIZE)
    if IS_TRAIN:
        # Phase A: batch statistics over the whole channel.
        mean = tl.zeros((), dtype=tl.float32)
        s2 = tl.zeros((), dtype=tl.float32)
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

        if HAS_TRACKING:
            rm = tl.load(running_mean_ptr + c)
            rv = tl.load(running_var_ptr + c)
            tl.store(running_mean_ptr + c, (1.0 - momentum) * rm + momentum * mean)
            tl.store(running_var_ptr + c, (1.0 - momentum) * rv + momentum * var)
    else:
        mean = tl.load(running_mean_ptr + c)
        var = tl.load(running_var_ptr + c)

    invstd = 1.0 / tl.sqrt(var + eps)
    if HAS_AFFINE:
        w = tl.load(weight_ptr + c)
        b = tl.load(bias_ptr + c)
    else:
        w = 1.0
        b = 0.0

    # Phase B: normalize + addcmul.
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
        out = torch.empty_like(x)

        is_train = bool(self.training)
        has_tracking = bool(self.track_running_stats)

        if is_train and has_tracking:
            rm = self.running_mean
            rv = self.running_var
        elif is_train:
            rm = torch.zeros(C, device=dev, dtype=torch.float32)
            rv = torch.ones(C, device=dev, dtype=torch.float32)
        else:
            if has_tracking:
                rm = self.running_mean.to(torch.float32)
                rv = self.running_var.to(torch.float32)
            else:
                rm = torch.zeros(C, device=dev, dtype=torch.float32)
                rv = torch.ones(C, device=dev, dtype=torch.float32)

        _bn2d_fused_kernel[(C,)](
            x, self.weight, self.bias, out, rm, rv,
            C, n_spatial, self.eps, self.momentum,
            IS_TRAIN=is_train, HAS_TRACKING=has_tracking, HAS_AFFINE=self.affine,
            BLOCK_SIZE=1024,
        )
        return out
