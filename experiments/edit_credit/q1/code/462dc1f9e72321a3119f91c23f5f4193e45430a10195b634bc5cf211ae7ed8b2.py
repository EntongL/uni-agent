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
    For each channel c:
      - compute mean/var over all N*L elements
      - normalize and write to out[0, :, c, :] and out[1, :, c, :]
    """
    c = tl.program_id(0)

    # Compute mean and var over N*L elements for channel c
    # x[n, c, l] is at offset n*C*L + c*L + l
    total = N * L
    # We loop over N and L in tiles
    s1 = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    s2 = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    cnt = tl.zeros((), dtype=x_ptr.dtype.element_ty)

    for n0 in range(0, N, BLOCK_N):
        for l0 in range(0, L, BLOCK_L):
            n_idx = n0 + tl.arange(0, BLOCK_N)
            l_idx = l0 + tl.arange(0, BLOCK_L)
            # 2D tile: [BLOCK_N, BLOCK_L]
            offs = n_idx[:, None] * C * L + c * L + l_idx[None, :]
            mask_n = n_idx < N
            mask_l = l_idx < L
            mask = mask_n[:, None] & mask_l[None, :]
            tile = tl.load(x_ptr + offs, mask=mask, other=0.0)
            tile_f = tile.to(tl.float32)
            s1 += tl.sum(tile_f)
            s2 += tl.sum(tile_f * tile_f)
            cnt += tl.sum((mask.to(tl.float32)))

    mean = s1 / cnt
    # variance (unbiased, like PyTorch BN)
    # PyTorch uses unbiased variance: sum((x-mean)^2) / (count-1)
    # = (s2 - 2*mean*s1 + count*mean^2) / (count-1)
    # = (s2 - count*mean^2) / (count-1)
    var = (s2 - cnt * mean * mean) / (cnt - 1.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    # Now normalize and write output
    # out shape: [2, N, C, L]
    # out[s, n, c, l] at offset s*N*C*L + n*C*L + c*L + l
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
                normed = (tile - mean) * rstd
                if AFFINE:
                    w = tl.load(weight_ptr + c).to(tl.float32)
                    b = tl.load(bias_ptr + c).to(tl.float32)
                    normed = normed * w + b
                normed = normed.to(x_ptr.dtype.element_ty)
                tl.store(out_ptr + offs_out, normed, mask=mask)

    # Update running stats
    if TRACK_RUNNING:
        rm = tl.load(running_mean_ptr + c)
        rv = tl.load(running_var_ptr + c)
        new_rm = (1.0 - momentum) * rm + momentum * mean
        new_rv = (1.0 - momentum) * rv + momentum * var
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

        # Register the same buffers/params as nn.BatchNorm1d
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.num_batches_tracked = nn.Parameter(torch.tensor(0), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, L = x.shape
        out = torch.empty((2, N, C, L), device=x.device, dtype=x.dtype)

        BLOCK_N = 4
        BLOCK_L = 64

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
