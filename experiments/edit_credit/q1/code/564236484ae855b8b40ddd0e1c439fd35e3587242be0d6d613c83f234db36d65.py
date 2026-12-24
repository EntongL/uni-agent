import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_prod_kernel(
    x_ptr, gamma_ptr, beta_ptr, mean_ptr, var_ptr, out_ptr,
    total_rows,
    eps,
    NUM_FEATURES: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
):
    # Output shape: [batch_size, 1, H, W], total_rows = batch_size * H
    # Each row has W elements
    # Grid: 256 programs
    # Each program handles multiple rows, looping with stride = num_programs
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for row in range(pid, total_rows, num_progs):
        b = row // H
        h = row % H
        w_off = tl.arange(0, W)

        result = tl.zeros((W,), dtype=x_ptr.dtype.element_ty)
        for c in tl.range(0, NUM_FEATURES):
            ptr = x_ptr + b * NUM_FEATURES * H * W + c * H * W + h * W + w_off
            val = tl.load(ptr)
            g = tl.load(gamma_ptr + c)
            bval = tl.load(beta_ptr + c)
            rm = tl.load(mean_ptr + c)
            rv = tl.load(var_ptr + c)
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

        # Compute batch statistics (training mode)
        batch_mean = torch.mean(x, dim=[0, 2, 3])
        batch_var = torch.var(x, dim=[0, 2, 3], unbiased=True)

        total_rows = batch_size * H
        grid = (256,)
        _bn_prod_kernel[grid](
            x, gamma, beta, batch_mean, batch_var, out,
            total_rows, eps,
            NUM_FEATURES=C, H=H, W=W,
        )
        return out
