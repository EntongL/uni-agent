import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn1d_stack_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr,
    out_ptr,
    N, C, L,
    eps, momentum,
    AFFINE: tl.constexpr,
    TRACK_RUNNING: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Each program handles one channel c.
    x shape: [N, C, L] contiguous
    out shape: [2, N, C, L] contiguous
    Two-pass: first compute mean, then compute sum((x-mean)^2) for unbiased var.
    """
    c = tl.program_id(0)

    # Pass 1: compute mean over N*L elements for channel c
    s1 = tl.zeros((), dtype=tl.float64)
    cnt = 0

    for n0 in range(0, N, BLOCK_N):
        for l0 in range(0, L, BLOCK_L):
            n_idx = n0 + tl.arange(0, BLOCK_N)
            l_idx = l0 + tl.arange(0, BLOCK_L)
            offs = n_idx[:, None] * C * L + c * L + l_idx[None, :]
            mask_n = n_idx < N
            mask_l = l_idx < L
            mask = mask_n[:, None] & mask_l[None, :]
            tile = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float64)
            s1 += tl.sum(tile)
            cnt += tl.sum(mask.to(tl.float32)).to(tl.float64)

    mean64 = s1 / cnt
    mean_f32 = mean64.to(tl.float32)

    # Pass 2: compute sum of (x - mean)^2
    ss = tl.zeros((), dtype=tl.float64)
    for n0 in range(0, N, BLOCK_N):
        for l0 in range(0, L, BLOCK_L):
            n_idx = n0 + tl.arange(0, BLOCK_N)
            l_idx = l0 + tl.arange(0, BLOCK_L)
            offs = n_idx[:, None] * C * L + c * L + l_idx[None, :]
            mask_n = n_idx < N
            mask_l = l_idx < L
            mask = mask_n[:, None] & mask_l[None, :]
            tile = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float64)
            diff = tile - mean64
            ss += tl.sum(diff * diff)

    # Unbiased variance like PyTorch BN
    cnt_f64 = cnt.to(tl.float64)
    var64 = ss / (cnt_f64 - 1.0)
    var_f32 = var64.to(tl.float32)
    rstd_f32 = (1.0 / tl.sqrt(var_f32 + eps)).to(tl.float32)

    # Normalize and write output to both stack positions
    for s in tl.static_range(2):
        base_out = s * N * C * L
        for n0 in range(0, N, BLOCK_N):
            for l0 in range(0, L, BLOCK_L):
                n_idx = n0 + tl.arange(0, BLOCK_N)
                l_idx = l0 + tl.arange(0, BLOCK_L)
                offs_in = n_idx[:, None] * C * L + c * L + l_idx[None, :]
                offs_out = base_out + n_idx[:, None] * C * L + c * L + l_idx[None, :]
                mask_n = n_idx < N
                mask_l = l_idx < L
                mask = mask_n[:, None] & mask_l[None, :]
                tile = tl.load(x_ptr + offs_in, mask=mask, other=0.0).to(tl.float32)
                normed = (tile - mean_f32) * rstd_f32
                if AFFINE:
                    w = tl.load(weight_ptr + c).to(tl.float32)
                    b = tl.load(bias_ptr + c).to(tl.float32)
                    normed = normed * w + b
                normed = normed.to(x_ptr.dtype.element_ty)
                tl.store(out_ptr + offs_out, normed, mask=mask)

    # Update running stats
    if TRACK_RUNNING:
        rm = tl.load(running_mean_ptr + c).to(tl.float64)
        rv = tl.load(running_var_ptr + c).to(tl.float64)
        new_rm = (1.0 - momentum) * rm + momentum * mean64
        new_rv = (1.0 - momentum) * rv + momentum * var64
        tl.store(running_mean_ptr + c, new_rm.to(running_mean_ptr.dtype.element_ty))
        tl.store(running_var_ptr + c, new_rv.to(running_var_ptr.dtype.element_ty))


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

        BLOCK_N = 4
        BLOCK_L = 32

        grid = (C,)
        _bn1d_stack_kernel[grid](
            x, self.weight, self.bias, self.running_mean, self.running_var,
            out,
            N, C, L,
            self.eps, self.momentum,
            AFFINE=self.affine,
            TRACK_RUNNING=self.track_running_stats,
            BLOCK_L=BLOCK_L,
            BLOCK_N=BLOCK_N,
        )
        return out
