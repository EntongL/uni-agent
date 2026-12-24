import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn1d_stack_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr,
    out_ptr,
    N, C, L, NL,
    eps, momentum,
    AFFINE: tl.constexpr,
    TRACK_RUNNING: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Each program handles one channel c.
    x shape: [N, C, L] contiguous, so element (n, c, l) is at n*C*L + c*L + l
    For a fixed channel c, the N*L elements are NOT contiguous in memory.
    We use 2D indexing: n in [0,N), l in [0,L)
    out shape: [2, N, C, L] contiguous
    """
    c = tl.program_id(0)

    # We need to sum over all (n, l) pairs for this channel.
    # x[n, c, l] is at offset n * C * L + c * L + l
    # Strategy: iterate over n, and for each n, load a 1D row of L elements.
    # L might not be power of 2, so use BLOCK_SIZE >= next_pow2(L) with masking.

    # Pass 1: compute sum
    s1 = tl.zeros((), dtype=tl.float32)
    cnt = tl.zeros((), dtype=tl.float32)

    for n in range(N):
        l_idx = tl.arange(0, BLOCK_SIZE)
        mask_l = l_idx < L
        offs = n * C * L + c * L + l_idx
        row = tl.load(x_ptr + offs, mask=mask_l, other=0.0)
        s1 += tl.sum(row)
        cnt += tl.sum(mask_l.to(tl.float32))

    mean = s1 / cnt

    # Pass 2: compute sum of (x - mean)^2
    ss = tl.zeros((), dtype=tl.float32)
    for n in range(N):
        l_idx = tl.arange(0, BLOCK_SIZE)
        mask_l = l_idx < L
        offs = n * C * L + c * L + l_idx
        row = tl.load(x_ptr + offs, mask=mask_l, other=0.0)
        diff = row - mean
        ss += tl.sum(diff * diff)

    # Unbiased variance
    var = ss / (cnt - 1.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    # Normalize and write to both stack positions
    for s in tl.static_range(2):
        base_out = s * N * C * L
        for n in range(N):
            l_idx = tl.arange(0, BLOCK_SIZE)
            mask_l = l_idx < L
            offs_in = n * C * L + c * L + l_idx
            offs_out = base_out + n * C * L + c * L + l_idx
            row = tl.load(x_ptr + offs_in, mask=mask_l, other=0.0)
            normed = (row - mean) * rstd
            if AFFINE:
                w = tl.load(weight_ptr + c)
                b = tl.load(bias_ptr + c)
                normed = normed * w + b
            tl.store(out_ptr + offs_out, normed, mask=mask_l)

    # Update running stats
    if TRACK_RUNNING:
        rm = tl.load(running_mean_ptr + c)
        rv = tl.load(running_var_ptr + c)
        new_rm = (1.0 - momentum) * rm + momentum * mean
        new_rv = (1.0 - momentum) * rv + momentum * var
        tl.store(running_mean_ptr + c, new_rm)
        tl.store(running_var_ptr + c, new_rv)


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

        # BLOCK_SIZE must be power of 2 and >= L
        BLOCK_SIZE = triton.next_power_of_2(L)

        grid = (C,)
        _bn1d_stack_kernel[grid](
            x, self.weight, self.bias, self.running_mean, self.running_var,
            out,
            N, C, L, N * L,
            self.eps, self.momentum,
            AFFINE=self.affine,
            TRACK_RUNNING=self.track_running_stats,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
