import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(X, IDX, OUT,
                        H, W, C, HW,
                        POOL_H, POOL_W, BLOCK_W: tl.constexpr):
    # 1 scalar output per (b,ci,h,w).  Reference:
    #   y = gather(x, dim=2, idx);  out = AdaptiveAvgPool2d((POOL_H,POOL_W))(y)
    #   y[b,ci,kh,w2]  = x[b,ci, idx[b,ci,kh,w2], w2]
    #   out[b,ci,h,w]  = mean over (kh,w2) in [h,h+POOL_H)x[w,w+POOL_W) of y[b,ci,kh,w2]
    #                   = (1/(POOL_H*POOL_W)) * sum_{kh in [h,h+POOL_H)}
    #                       sum_{w2 in [w,w+POOL_W)} x[b,ci, idx[b,ci,kh,w], w2]
    #
    # Total outputs N = C*HW*HW.  Fixed 2D grid (G0,G1) with G0*G1 <= 65535; each
    # program loops over its strided flat outputs (uniform decomposition per output).
    G0 = tl.num_programs(0)
    G1 = tl.num_programs(1)
    pid = tl.program_id(0) * G1 + tl.program_id(1)
    step = G0 * G1

    N = C * HW * HW
    w2 = tl.arange(0, BLOCK_W)
    mask = w2 < W
    wmask = (w2 < POOL_W) & (w2 < W)

    i = pid
    while i < N:
        w = i % W
        tmp = i // W
        h = tmp % H
        bc = tmp // H
        bcHW = bc * HW

        s = tl.zeros((), dtype=X.dtype.element_ty)
        for kh in tl.range(0, POOL_H):
            g = tl.load(IDX + (bcHW + h + kh) * W + w)
            v = tl.load(X + (bcHW + g) * W + w2, mask=mask, other=0.0)
            s += tl.sum(tl.where(wmask, v, 0.0))
        mean = s / (POOL_H * POOL_W)
        tl.store(OUT + bcHW * HW + h * W + w, mean)
        i += step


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
        G1 = 4096
        G0 = (65535 // G1) + 1  # 16 -> grid product 65536
        grid = (G0, G1)
        _gather_pool_kernel[grid](
            x, indices, out,
            H, W, C, H * W,
            pool_h, pool_w, BLOCK_W,
        )
        return out
