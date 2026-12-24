import torch
import triton
import triton.language as tl


@triton.jit
def _clip_reduce_last_kernel(X, OUT, clip_value, K, RED_FULL, BLK_K: tl.constexpr):
    """X is (M, K) row-major contiguous, K pow2. OUT is (M,).
    OUT[m] = (1/RED_FULL) * sum_{k<RED_FULL} clip(X[m,k], 0, clip_value).
    Lanes k in [RED_FULL, K) are masked off (they hold pad zeros)."""
    m = tl.program_id(0)
    base = X + m * K
    offs_k = tl.arange(0, BLK_K)
    mask = offs_k < RED_FULL
    x = tl.load(base + offs_k, mask=mask)
    xc = tl.minimum(tl.maximum(x, 0.0), clip_value.to(x.dtype))
    xc = tl.where(mask, xc, 0.0)
    total = tl.sum(xc)
    res = total / RED_FULL.to(x.dtype)
    tl.store(OUT + m, res)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, mean_value):
        super().__init__()
        self.clip_value = clip_value
        self.mean_value = mean_value

    def forward(self, x):
        clip_value = float(self.clip_value)
        mean_value = int(self.mean_value)
        ndim = x.dim()
        if mean_value < 0:
            mean_value += ndim

        # Reduction-extent and leading element count after placing reduction axis last.
        red_extent = int(x.shape[mean_value])
        total_el = int(x.numel())
        lead_numel = total_el // red_extent
        K = int(triton.next_power_of_2(red_extent))

        if (mean_value == ndim - 1) and x.is_contiguous():
            # Fast path: reduction already trailing contiguous. Build (M, K) without permute.
            x2 = x.reshape(lead_numel, red_extent)
            if K == red_extent:
                x2c = x2
            else:
                x2c = torch.zeros((lead_numel, K), device=x.device, dtype=x.dtype)
                x2c[:, :red_extent] = x2
        else:
            xd = x.movedim(mean_value, ndim - 1).reshape(lead_numel, red_extent)
            if K == red_extent:
                x2c = xd.contiguous()
            else:
                x2c = torch.zeros((lead_numel, K), device=x.device, dtype=x.dtype)
                x2c[:, :red_extent] = xd.contiguous()

        M = lead_numel
        out_flat = torch.empty((M,), device=x.device, dtype=x.dtype)
        _clip_reduce_last_kernel[(M,)](x2c, out_flat, clip_value, K, red_extent, BLK_K=K)

        out_shape = list(x.shape)
        del out_shape[mean_value]
        return out_flat.reshape(out_shape)
