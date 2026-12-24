import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(X, IDX, OUT,
                        B, C, H, W, F,
                        POH, POW,
                        RH, RW,
                        BLOCK_W: tl.constexpr):
    """Fused gather(dim=2) + AdaptiveAvgPool2d((POH,POW)).

    x:  (B, C, H, W) float32
    idx: (B, C, F, W) int64  -> idx[b,c,f,w] in [0, H)
    out: (B, C, POH, POW) float32

    AdaptiveAvgPool2d integer-ratio semantics:
      ratio_h = H // POH, ratio_w = W // POW
      out[b,c,oh,ow] = mean over (f in [oh*ratio_h,(oh+1)*ratio_h),
                                  w in [ow*ratio_w,(ow+1)*ratio_w))
                       of x[b,c, idx[b,c,f,w], w]
    """
    pid = tl.program_id(0)
    pow2 = POW * POW
    pow2c = pow2 * C
    b = pid // pow2c
    rem = pid % pow2c
    c = rem // pow2
    rem2 = rem % pow2
    oh = rem2 // POW
    ow = rem2 % POW

    f_start = oh * RH
    w_start = ow * RW

    idx_base = b * C * F * W + c * F * W + w_start
    x_base = b * C * H + c * H + w_start
    out_off = b * C * pow2c + c * pow2 + oh * POW + ow

    # ---- H-window (ratio_h): adaptive-avgpool window over feature dim ----
    h_vec = tl.arange(0, BLOCK_W)
    h_mask = h_vec < RH
    total = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for k in range(0, RH):
        f = f_start + k
        # ---- W-window (ratio_w): adaptive-avgpool window over width dim ----
        w_vec = tl.arange(0, BLOCK_W)
        w_mask = w_vec < RW
        idx = tl.load(IDX + idx_base + f * W + w_vec, mask=w_mask, other=0).to(tl.int64)
        val = tl.load(X + x_base + idx * W + w_vec, mask=w_mask, other=0.0)
        total += tl.sum(val, axis=0)

    tl.store(OUT + out_off, tl.sum(total, axis=0) / (RH * RW))


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = tuple(pool_output_size)

    def forward(self, x, indices):
        B, C, H, W = x.shape
        F = self.num_features
        poh, pow_ = self.pool_output_size
        rh = H // poh
        rw = W // pow_

        out = torch.empty((B, C, poh, pow_), dtype=x.dtype, device=x.device)
        idx64 = indices.contiguous().to(torch.int64)

        BW = max(triton.next_power_of_2(rh), triton.next_power_of_2(rw), 1)
        grid = (B * C * poh * pow_,)
        _gather_pool_kernel[grid](
            x.contiguous(), idx64, out,
            B, C, H, W, F, poh, pow_, rh, rw,
            BLOCK_W=BW,
        )
        return out
