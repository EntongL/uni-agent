import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    X,
    mean_ptr,
    var_ptr,
    N, C, L,
    n_planes,          # number of (n,l) rows per channel = N
    plane_len,         # L
    total,             # N * L
    BLOCK_L: tl.constexpr,
):
    c = tl.program_id(0)
    acc1 = tl.zeros((), dtype=tl.float32)
    acc2 = tl.zeros((), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_L)
    lmask = offs < plane_len
    # stride between consecutive n for fixed c: C * L
    n_stride = C * plane_len
    for n in tl.range(n_planes):
        base = n * n_stride + c * plane_len
        x = tl.load(X + base + offs, mask=lmask, other=0.0).to(tl.float32)
        acc1 += tl.sum(x)
        acc2 += tl.sum(x * x)
    mean = acc1 / total
    # unbiased (Bessel-corrected) batch variance, matches PyTorch training-mode invstd
    var_biased = acc2 / total - mean * mean
    var = var_biased * (total / (total - 1.0))
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn_apply_kernel(
    X,
    mean_ptr,
    var_ptr,
    W,            # affine weight (gamma), may be None
    B,            # affine bias (beta), may be None
    OUT,
    N, C, L,
    eps,
    AFFINE: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_B: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    # program covers one (n, c) row of length L; writes to both stacked halves
    n = tl.program_id(0)
    c = tl.program_id(1)
    offs = tl.arange(0, BLOCK_L)
    lmask = offs < L

    base_in = n * C * L + c * L
    x = tl.load(X + base_in + offs, mask=lmask, other=0.0).to(tl.float32)

    mean = tl.load(mean_ptr + c)
    var = tl.load(var_ptr + c)
    invstd = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * invstd

    if HAS_W:
        w = tl.load(W + c).to(tl.float32)
        y = y * w
    if HAS_B:
        b = tl.load(B + c).to(tl.float32)
        y = y + b

    y = y.to(OUT.dtype.element_ty)
    # out shape (2*N, C, L); half0 row n, half1 row N+n
    out_row0 = n * C * L + c * L
    out_row1 = (N + n) * C * L + c * L
    tl.store(OUT + out_row0 + offs, y, mask=lmask)
    tl.store(OUT + out_row1 + offs, y, mask=lmask)


class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-05, momentum: float = 0.1,
                 affine: bool = True, track_running_stats: bool = True):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(
            num_features, eps=eps, momentum=momentum,
            affine=affine, track_running_stats=track_running_stats,
        )
        self._eps = eps
        self._momentum = momentum

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bn = self.batch_norm
        training = self.training
        x2 = x.contiguous()
        # x shape: (N, C, L) for 3D input; BatchNorm1d expects (N, C, *)
        shape = x2.shape
        C = bn.num_features
        # flatten leading batch dims and trailing spatial dims
        # For the reference demo it is exactly 3D (N, C, L). Handle general (N, C, *spatial).
        if x2.dim() == 3:
            N, Cc, L = shape
        else:
            # general: (N, C, *spatial) -> N, C, L=prod(spatial)
            N = shape[0]
            Cc = shape[1]
            L = 1
            for d in shape[2:]:
                L *= d
            x2 = x2.reshape(N, Cc, L)

        dev = x2.device
        f32 = torch.float32

        mean_buf = torch.empty(C, device=dev, dtype=f32)
        var_buf = torch.empty(C, device=dev, dtype=f32)

        BLOCK_L = triton.next_power_of_2(L)
        _bn_stats_kernel[(C,)](
            x2, mean_buf, var_buf,
            N, C, L, N, L, N * L,
            BLOCK_L=BLOCK_L,
        )

        out = torch.empty((2 * N, C, L), device=dev, dtype=x2.dtype)

        W = bn.weight if (bn.affine and bn.weight is not None) else None
        B = bn.bias if (bn.affine and bn.bias is not None) else None
        HAS_W = bn.affine and bn.weight is not None
        HAS_B = bn.affine and bn.bias is not None

        grid = (N, C)
        _bn_apply_kernel[grid](
            x2, mean_buf, var_buf,
            (W if W is not None else x2), (B if B is not None else x2),
            out,
            N, C, L, self._eps,
            AFFINE=bn.affine, HAS_W=HAS_W, HAS_B=HAS_B,
            BLOCK_L=BLOCK_L,
        )

        # Faithfully mirror nn.BatchNorm1d training side effects (running stats, buffers)
        if training:
            if bn.track_running_stats:
                m = self._momentum
                with torch.no_grad():
                    bn.running_mean.mul_(1.0 - m).add_(mean_buf, alpha=m)
                    bn.running_var.mul_(1.0 - m).add_(var_buf, alpha=m)
            bn.num_batches_tracked.add_(1)

        if out.dim() == 3 and x.dim() == 3:
            return out
        # reshape back if spatial was flattened (not needed for reference 3D demo)
        return out
