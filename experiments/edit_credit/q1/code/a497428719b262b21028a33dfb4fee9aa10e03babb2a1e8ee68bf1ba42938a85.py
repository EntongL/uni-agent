import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _normalize_affine_stack_kernel(
    x_ptr, mean_ptr, rstd_ptr, weight_ptr, bias_ptr,
    out_ptr,
    N, C, L,
    NL,
    AFFINE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Elementwise: for each (n, c, l), compute (x - mean[c]) * rstd[c] * weight[c] + bias[c]
    Write to out[0, n, c, l] and out[1, n, c, l].
    Grid: (N * C,) programs, each handles L elements for one (n, c) pair.
    """
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    l_idx = tl.arange(0, BLOCK_SIZE)
    mask_l = l_idx < L

    # Load x[n, c, :]
    offs_in = n * C * L + c * L + l_idx
    row = tl.load(x_ptr + offs_in, mask=mask_l, other=0.0)

    # Load per-channel stats
    mean_c = tl.load(mean_ptr + c)
    rstd_c = tl.load(rstd_ptr + c)

    normed = (row - mean_c) * rstd_c
    if AFFINE:
        w = tl.load(weight_ptr + c)
        b = tl.load(bias_ptr + c)
        normed = normed * w + b

    # Write to both stack positions
    for s in tl.static_range(2):
        base_out = s * N * C * L
        offs_out = base_out + n * C * L + c * L + l_idx
        tl.store(out_ptr + offs_out, normed, mask=mask_l)


class ModelNew(nn.Module):
    def __init__(
        self,
        num_features: int,
        eps: float = 1e-05,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, L = x.shape
        out = torch.empty((2, N, C, L), device=x.device, dtype=x.dtype)

        # Compute batch statistics using torch (matches NPU reduction exactly)
        # BN1d normalizes over dims (0, 2) for each channel
        mean = torch.mean(x, dim=(0, 2))  # [C]
        var = torch.var(x, dim=(0, 2), unbiased=True)  # [C]
        rstd = torch.rsqrt(var + self.eps)  # [C]

        # Update running stats
        if self.track_running_stats:
            self.running_mean.data.mul_(1.0 - self.momentum).add_(mean, alpha=self.momentum)
            self.running_var.data.mul_(1.0 - self.momentum).add_(var, alpha=self.momentum)

        # Triton kernel for elementwise normalize + affine + stack
        BLOCK_SIZE = triton.next_power_of_2(L)
        grid = (N * C,)
        _normalize_affine_stack_kernel[grid](
            x, mean, rstd, self.weight, self.bias,
            out,
            N, C, L, N * L,
            AFFINE=self.affine,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
