import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_prod_kernel_eval(
    x_ptr, gamma_ptr, beta_ptr, running_mean_ptr, running_var_ptr, out_ptr,
    H, W, eps,
    NUM_FEATURES: tl.constexpr,
):
    # Each program handles one row (one h) for one batch element
    # Grid: (batch_size, H)
    b = tl.program_id(0)
    h = tl.program_id(1)
    w_off = tl.arange(0, 256)

    result = tl.zeros((256,), dtype=x_ptr.dtype.element_ty)
    for c in tl.range(0, NUM_FEATURES):
        ptr = x_ptr + b * NUM_FEATURES * H * W + c * H * W + h * W + w_off
        val = tl.load(ptr)
        g = tl.load(gamma_ptr + c)
        bval = tl.load(beta_ptr + c)
        rm = tl.load(running_mean_ptr + c)
        rv = tl.load(running_var_ptr + c)
        normalized = (val - rm) * tl.math.rsqrt(rv + eps) * g + bval
        if c == 0:
            result = normalized
        else:
            result = result * normalized

    tl.store(out_ptr + b * H * W + h * W + w_off, result)


@triton.jit
def _bn_prod_kernel_train(
    x_ptr, gamma_ptr, beta_ptr, out_ptr,
    batch_size, H, W, eps,
    NUM_FEATURES: tl.constexpr,
):
    # Training mode: compute batch stats per channel
    # Grid: (batch_size, H)
    b = tl.program_id(0)
    h = tl.program_id(1)
    w_off = tl.arange(0, 256)

    # We need mean and var over (batch, H, W) for each channel
    # This is expensive in-kernel, so we precompute on host
    # Instead, pass precomputed mean/var as pointers
    # Actually let's just use the eval kernel with precomputed stats
    # For training mode, we compute stats on host and pass them in

    result = tl.zeros((256,), dtype=x_ptr.dtype.element_ty)
    for c in tl.range(0, NUM_FEATURES):
        ptr = x_ptr + b * NUM_FEATURES * H * W + c * H * W + h * W + w_off
        val = tl.load(ptr)
        g = tl.load(gamma_ptr + c)
        bval = tl.load(beta_ptr + c)
        # For training mode, we pass batch mean/var through running_mean/var pointers
        rm = tl.load(running_mean_ptr + c)
        rv = tl.load(running_var_ptr + c)
        normalized = (val - rm) * tl.math.rsqrt(rv + eps) * g + bval
        if c == 0:
            result = normalized
        else:
            result = result * normalized

    tl.store(out_ptr + b * H * W + h * W + w_off, result)


class ModelNew(nn.Module):
    def __init__(self, num_features=3, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm2d = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, C, H, W = x.shape
        out = torch.empty(batch_size, 1, H, W, device=x.device, dtype=x.dtype)
        eps = self.batchnorm2d.eps

        if self.batchnorm2d.affine:
            gamma = self.batchnorm2d.weight
            beta = self.batchnorm2d.bias
        else:
            gamma = torch.ones(C, device=x.device, dtype=x.dtype)
            beta = torch.zeros(C, device=x.device, dtype=x.dtype)

        if self.training:
            # Compute batch statistics
            batch_mean = torch.mean(x, dim=[0, 2, 3])
            batch_var = torch.var(x, dim=[0, 2, 3], unbiased=False)
        else:
            batch_mean = self.batchnorm2d.running_mean
            batch_var = self.batchnorm2d.running_var

        grid = (batch_size, H)
        _bn_prod_kernel_eval[grid](
            x, gamma, beta, batch_mean, batch_var,
            out, H, W, eps, NUM_FEATURES=C
        )
        return out
