import torch
import triton
import triton.language as tl


@triton.jit
def _clip_reduce_last_kernel(X, OUT, clip_value, K, M, RED_FULL, BLK_K: tl.constexpr):
    """X is (M, K) row-major contiguous. OUT is (M,).
    OUT[m] = mean_k(clip(X[m,k], 0, clip_value)) over the RED_FULL counted lanes.
    K is a power of two >= true reduction extent; lanes with k>=RED_FULL are masked."""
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

        # Move the reduction axis to the trailing position, then flatten leading axes.
        xd = x.movedim(mean_value, ndim - 1)
        red_extent = int(xd.shape[-1])
        lead_numel = int(xd.numel() // red_extent)
        # contiguous 2D (M, K) where K is pow2 >= red_extent holding the reduction lane
        K = int(triton.next_power_of_2(max(1, red_extent)))
        src = xd.reshape(-1, red_extent)
        if K == red_extent:
            x2 = src.contiguous()
        else:
            pad = torch.zeros((lead_numel, K), device=x.device, dtype=x.dtype)
            pad[:, :red_extent] = src
            x2 = pad
        M = int(x2.shape[0])
        out_flat = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLK_K = K
        _clip_reduce_last_kernel[(M,)](x2, out_flat, clip_value, K, M, red_extent, BLK_K=BLK_K)

        # Reconstruct the non-reduced output shape (original shape minus reduction axis).
        out_shape = list(x.shape)
        del out_shape[mean_value]
        return out_flat.reshape(out_shape)
