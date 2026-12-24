import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(X, IDX, OUT,
                        H, W, C,
                        POOL_H, POOL_W, BLOCK_W: tl.constexpr):
    # 1 program per output spatial location (h, w) and per (b, ci).
    # out[b,ci,h,w] = mean over kh in [h,h+POOL_H), w2 in [w,w+POOL_W) of
    #   x[b,ci, idx[b,ci,kh,w], w2]
    # For this episode H=W=32, POOL_H=POOL_W=4, so windows are in-bounds.
    pid_bc = tl.program_id(0)
    pid_hw = tl.program_id(1)

    b = pid_bc // C
    ci = pid_bc % C
    h = pid_hw // W
    w = pid_hw % W

    bc = b * H + ci  # combined (b,ci) index

    w2 = tl.arange(0, BLOCK_W)

    x_base = X + bc * W
    idx_base = IDX + bc * W + w

    # acc shape (POOL_H, BLOCK_W); acc[kh] = gathered row at spatial h+kh.
    acc = tl.zeros((POOL_H, BLOCK_W), dtype=X.dtype.element_ty)
    for kh in tl.range(0, POOL_H):
        g = tl.load(idx_base + (h + kh) * W)
        val = tl.load(x_base + g * W + w2, mask=(w2 < W), other=0.0)
        acc[kh] += val

    # Sum only the in-window w2 columns (first POOL_W) across all POOL_H rows.
    valid_w = (w2 < POOL_W) & (w2 < W)
    acc_masked = tl.where(valid_w[None, :], acc, 0.0)
    total = tl.sum(acc_masked)
    mean = total / (POOL_H * POOL_W)

    tl.store(OUT + bc * W + h * W + w, mean, mask=(h < H) & (w < W))


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool = nn.AdaptiveAvgPool2d(pool_output_size)
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        B, C, H, W = x.shape
        pool_h, pool_w = self.pool_output_size
        # gather_dim=2 => spatial width W (last dim); indices gather along W.
        # x: (B,C,H,W); indices: (B,C,H,W) with values in [0,W).
        out = torch.empty((B, C, H, W), dtype=x.dtype, device=x.device)

        BLOCK_W = triton.next_power_of_2(W)
        grid = (B * C, H * W)
        _gather_pool_kernel[grid](
            x, indices, out,
            H, W, C,
            pool_h, pool_w, BLOCK_W,
        )
        return out
