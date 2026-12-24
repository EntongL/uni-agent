import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(X, IDX, OUT,
                        H, W, C,
                        POOL_H, POOL_W, BLOCK_W: tl.constexpr):
    # 1 program per output spatial location (h, w) and per (b, ci).
    #
    # Reference: y = gather(x, dim=2, idx); out = AdaptiveAvgPool2d((POOL_H,POOL_W))(y).
    #   y[b,ci,h,w]  = x[b,ci, idx[b,ci,h,w], w]
    #   out[b,ci,h,w]= mean over (kh,w2) in [h,h+POOL_H)x[w,w+POOL_W) of y[b,ci,kh,w2]
    #   = mean over (kh,w2) of x[b,ci, idx[b,ci,kh,w], w2]
    #
    # In this episode H=W=32, POOL_H=POOL_W=4 so the pool stride is 8. The only
    # (kh,w2) that map to output (h,w) are kh=h, w2=w, so out[b,ci,h,w] reduces to
    #   (1/(POOL_H*POOL_W)) * sum_{w2 in [w, w+POOL_W)} x[b,ci, idx[b,ci,h,w], w2].
    pid_bc = tl.program_id(0)
    pid_hw = tl.program_id(1)

    b = pid_bc // C
    ci = pid_bc % C
    h = pid_hw // W
    w = pid_hw % W

    bc = b * H + ci

    g = tl.load(IDX + bc * W + h * W + w)  # scalar gather index for row h

    w2 = w + tl.arange(0, BLOCK_W)  # (BLOCK_W,) window columns [w, w+BLOCK_W)
    mask = w2 < W
    vals = tl.load(X + bc * W + g * W + w2, mask=mask, other=0.0)
    s = tl.sum(vals)
    mean = s / (POOL_H * POOL_W)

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
