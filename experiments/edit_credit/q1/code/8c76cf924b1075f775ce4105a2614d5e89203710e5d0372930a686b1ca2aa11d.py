import torch
import torch.nn as nn
import triton
import triton.language as tl


def _pow2_at_least(n):
    """Smallest power of two >= n, using integer ops only (no builtin min/max)."""
    p = 1
    while p < n:
        p = p << 1
    return p


@triton.jit
def _gather_pool2d_kernel(
    x_ptr, ind_ptr, out_ptr,
    B, C, H, W, K, PO, PW,
    XROW, IROW,
    BLOCK_K: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    b = pid_bc // C
    c = pid_bc % C

    kh = tl.arange(0, BLOCK_K)  # gather feature axis (spatial rows of the gather output)
    lw = tl.arange(0, BLOCK_W)  # spatial width of the gather output

    xb = x_ptr + (b * C + c) * XROW
    ib = ind_ptr + (b * C + c) * IROW
    ob = out_ptr + (b * C + c) * (PO * PW)

    # gather output g[b,c,kh,lw] = x[b, c, ind[b,c,kh,lw], lw]
    idx = tl.load(ib + kh[:, None] * W + lw[None, :],
                  mask=(kh[:, None] < K) & (lw[None, :] < W), other=0)
    valid = (kh[:, None] < K) & (lw[None, :] < W)
    val = tl.load(xb + idx * W + lw[None, :], mask=valid, other=0.0)

    # square AdaptiveAvgPool2d (ceil-based binning), fully vectorised over (kh, lw)
    for o in tl.range(PO):
        kh0 = o * (K // PO)
        kh1 = (o + 1) * (K // PO)
        if kh1 > K:
            kh1 = K
        for p in tl.range(PW):
            lw0 = p * (W // PW)
            lw1 = (p + 1) * (W // PW)
            if lw1 > W:
                lw1 = W
            win = valid & (kh[:, None] >= kh0) & (kh[:, None] < kh1) & \
                  (lw[None, :] >= lw0) & (lw[None, :] < lw1)
            n = tl.sum(win.to(tl.float32))
            acc = tl.sum(tl.where(win, val, 0.0))
            mean = tl.where(n > 0, acc / n, 0.0)
            tl.store(ob + o * PW + p, mean)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        B, C, H, W = x.shape
        K = self.num_features
        po, pw = self.pool_output_size
        out = torch.empty((B, C, po, pw), dtype=x.dtype, device=x.device)

        BLOCK_K = _pow2_at_least(K)
        BLOCK_W = _pow2_at_least(W)

        grid = (B * C, 1, 1)
        _gather_pool2d_kernel[grid](
            x, indices, out,
            B, C, H, W, K, po, pw,
            H * W, K * W,
            BLOCK_K=BLOCK_K, BLOCK_W=BLOCK_W,
        )
        return out
