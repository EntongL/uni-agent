import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_diag_kernel(x_ptr, gmean_ptr, gvar_ptr, ginvstd_ptr,
                      mineinvstd_ptr, res_ptr,
                      n_c, n_spatial, eps, BLOCK_SIZE: tl.constexpr):
    """Per-channel batch stats + residual.

    Each program reduces one channel (contiguous n_spatial in NCHW) with a
    single fp32 sum. We emit, per channel c:
      gmean     = mean(x)
      gvar      = mean(x^2) - mean^2            (biased batch var)
      ginvstd   = 1/sqrt(gvar + eps)
      mineinvstd= 1/sqrt(E[(x-mean)^2] + eps)   (identical here)
      res       = sum_{s in channel} (x_s - mean)^2 - gvar * n_spatial
                  (==0 if reduction is self-consistent; huge if not)
    """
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
    var_b = s2 / n_spatial - mean * mean
    rstd_b = 1.0 / tl.sqrt(var_b + eps)
    var_m = var_b - mean * mean
    rstd_m = 1.0 / tl.sqrt(var_m + eps)

    # residual: sum((x-mean)^2) - var_b * n_spatial
    r2 = tl.zeros((), dtype=tl.float32)
    for start in range(0, n_spatial, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_spatial
        x = tl.load(base + idx, mask=mask).to(tl.float32)
        x = tl.where(mask, x, 0.0)
        d = x - mean
        r2 += tl.sum(d * d)
    res = r2 - var_b * n_spatial

    tl.store(gmean_ptr + c, mean)
    tl.store(gvar_ptr + c, var_b)
    tl.store(ginvstd_ptr + c, rstd_b)
    tl.store(mineinvstd_ptr + c, rstd_m)
    tl.store(res_ptr + c, res)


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
        else:
            self.register_buffer('running_mean', None)
            self.register_buffer('running_var', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        n_spatial = H * W
        dev = x.device

        gmean = torch.empty(C, device=dev, dtype=torch.float32)
        gvar = torch.empty(C, device=dev, dtype=torch.float32)
        ginvstd = torch.empty(C, device=dev, dtype=torch.float32)
        mineinvstd = torch.empty(C, device=dev, dtype=torch.float32)
        res = torch.empty(C, device=dev, dtype=torch.float32)

        _bn2d_diag_kernel[(C,)](
            x, gmean, gvar, ginvstd, mineinvstd, res,
            C, n_spatial, self.eps, BLOCK_SIZE=1024,
        )

        return torch.cat([gmean, gvar, ginvstd, mineinvstd, res])
