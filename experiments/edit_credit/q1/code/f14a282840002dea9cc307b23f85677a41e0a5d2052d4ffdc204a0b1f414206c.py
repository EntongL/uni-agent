import torch
import triton
import triton.language as tl


@triton.jit
def _clip_mean_dim1_kernel(X, OUT, clip_value, R, K, BLK_K: tl.constexpr):
    """Reduce over dim 1 (last/contiguous dim). X is (R, K) row-major contiguous.
    OUT is (R,). OUT[i] = mean_j(clip(X[i,j], 0, clip_value))."""
    row = tl.program_id(0)
    base = X + row * K
    offs_k = tl.arange(0, BLK_K)
    acc = tl.zeros((BLK_K,), dtype=X.dtype.element_ty)
    # loop tiles over K in case K > BLK_K
    for k0 in range(0, K, BLK_K):
        cols = k0 + offs_k
        mask = cols < K
        x = tl.load(base + cols, mask=mask)
        xc = tl.minimum(tl.maximum(x, 0.0), clip_value.to(x.dtype))
        acc += tl.where(mask, xc, 0.0)
    total = tl.sum(acc)
    res = total / K.to(X.dtype.element_ty)
    tl.store(OUT + row, res)


@triton.jit
def _clip_mean_dim0_kernel(X, OUT, clip_value, R, K, BLK_R: tl.constexpr):
    """Reduce over dim 0. X is (R, K) row-major contiguous.
    OUT is (K,). OUT[j] = mean_i(clip(X[i,j], 0, clip_value))."""
    col = tl.program_id(0)
    offs_r = tl.arange(0, BLK_R)
    acc = tl.zeros((BLK_R,), dtype=X.dtype.element_ty)
    for r0 in range(0, R, BLK_R):
        rows = r0 + offs_r
        mask = rows < R
        x = tl.load(X + rows[:, None] * K + col, mask=mask[:, None])
        xc = tl.minimum(tl.maximum(x, 0.0), clip_value.to(x.dtype))
        acc += tl.where(mask, xc, 0.0)
    total = tl.sum(acc)
    res = total / R.to(X.dtype.element_ty)
    tl.store(OUT + col, res)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, mean_value):
        super().__init__()
        self.clip_value = clip_value
        self.mean_value = mean_value

    def forward(self, x):
        x = x.contiguous()
        clip_value = float(self.clip_value)
        mean_value = int(self.mean_value)
        if mean_value < 0:
            mean_value += x.dim()

        # Normalize to a 2D view when possible; this reference shape is 2D (R, K).
        if x.dim() == 2:
            R, K = x.shape
            R = int(R)
            K = int(K)
            if mean_value == 1:
                out = torch.empty((R,), device=x.device, dtype=x.dtype)
                BLK_K = 128
                # choose BLK_K as next power of two >= K, capped to avoid huge regs
                blk = 1
                while blk < K and blk < 2048:
                    blk *= 2
                BLK_K = blk
                _clip_mean_dim1_kernel[(R,)](x, out, clip_value, R, K, BLK_K=BLK_K)
                return out
            else:  # mean_value == 0
                out = torch.empty((K,), device=x.device, dtype=x.dtype)
                BLK_R = 128
                blk = 1
                while blk < R and blk < 2048:
                    blk *= 2
                BLK_R = blk
                _clip_mean_dim0_kernel[(K,)](x, out, clip_value, R, K, BLK_R=BLK_R)
                return out
        else:
            # Fallback general path: reshape so reduction dim is last, keep compute in Triton.
            # Move reduction dim to the end, flatten leading dims.
            xd = x.movedim(mean_value, -1)
            K = int(xd.shape[-1])
            R = int(xd.numel() // K)
            xd = xd.reshape(R, K)
            out = torch.empty((R,), device=x.device, dtype=x.dtype)
            blk = 1
            while blk < K and blk < 2048:
                blk *= 2
            BLK_K = blk
            _clip_mean_dim1_kernel[(R,)](xd, out, clip_value, R, K, BLK_K=BLK_K)
            # out shape is (R_prod_over_nonreduced...); reconstruct non-reduced shape
            new_shape = list(xd.shape[:-1])
            return out.reshape(new_shape)
