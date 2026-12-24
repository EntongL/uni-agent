import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_mean_kernel(x_ptr, mean_ptr, C, M, BLOCK_SIZE: tl.constexpr):
    # One program per channel c. Reduce over M = B*H*W elements to the mean.
    c = tl.program_id(0)
    base = x_ptr + c * M
    n = M
    s = tl.zeros((), dtype=tl.float64)
    for off in range(0, n, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float64)
        s += tl.sum(v)
    mean = s / n
    tl.store(mean_ptr + c, mean.to(tl.float32))


@triton.jit
def _bn_var_kernel(x_ptr, var_ptr, mean_ptr, C, M, BLOCK_SIZE: tl.constexpr):
    # One program per channel c. Compute E[(x-mean)^2] using the stored mean.
    c = tl.program_id(0)
    base = x_ptr + c * M
    n = M
    mean = tl.load(mean_ptr + c).to(tl.float64)
    s2 = tl.zeros((), dtype=tl.float64)
    for off in range(0, n, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float64)
        d = v - mean
        s2 += tl.sum(d * d)
    var = s2 / n
    tl.store(var_ptr + c, var.to(tl.float32))


@triton.jit
def _bn_apply_kernel(x_ptr, out_ptr, mean_ptr, var_ptr, gamma_ptr, beta_ptr,
                     C, M, eps, BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs; loop tiles with num_programs.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    n = C * M
    for off in range(pid * BLOCK_SIZE, n, nprog * BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n
        c = idx // M
        v = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float64)
        mean = tl.load(mean_ptr + c, mask=mask, other=0.0).to(tl.float64)
        var = tl.load(var_ptr + c, mask=mask, other=0.0).to(tl.float64)
        gamma = tl.load(gamma_ptr + c, mask=mask, other=1.0).to(tl.float64)
        beta = tl.load(beta_ptr + c, mask=mask, other=0.0).to(tl.float64)
        rstd = 1.0 / tl.sqrt(var + eps)
        y = (v - mean) * rstd * gamma + beta
        tl.store(out_ptr + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.num_features = num_features
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.zeros(1, dtype=torch.long))
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.eps = 1e-5
        self.momentum = 0.1
        self.track_running_stats = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        C = self.num_features
        B, _, H, W = x.shape
        M = B * H * W
        eps = self.eps

        mean = torch.empty(C, device=x.device, dtype=torch.float32)
        var = torch.empty(C, device=x.device, dtype=torch.float32)

        # Pass 1: per-channel means.
        _bn_mean_kernel[(C,)](x, mean, C, M, BLOCK_SIZE=4096)
        # Pass 2: per-channel variances.
        _bn_var_kernel[(C,)](x, var, mean, C, M, BLOCK_SIZE=4096)
        # Pass 3: normalize with a fixed grid of 256 programs.
        out = torch.empty_like(x)
        _bn_apply_kernel[(256,)](x, out, mean, var, self.weight, self.bias,
                                  C, M, eps, BLOCK_SIZE=4096)

        # Update running stats (in-place, mirrors nn.BatchNorm2d).
        with torch.no_grad():
            self.num_batches_tracked += 1
            nbt = self.num_batches_tracked.item()
            self.running_mean.mul_(1 - self.momentum).add_(mean, alpha=self.momentum)
            self.running_var.mul_(1 - self.momentum).add_(
                var * nbt / (nbt + 1), alpha=self.momentum)

        return out
