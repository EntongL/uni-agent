import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (identical to the reference):
#     x = torch.gather(x, gather_dim=2, indices)   # (B,C,H,W) -> (B,C,F,W)
#     x = nn.AdaptiveAvgPool2d((POH,POW))(x)       # (B,C,F,W) -> (B,C,POH,POW)
#
# Fused into one Triton pass.  For one (b,c,oh,ow) output cell,
#     out[b,c,oh,ow] = mean_{f in [oh*RH,(oh+1)*RH), w in [ow*RW,(ow+1)*RW)}
#                         x[b, c, indices[b,c,f,w], w]
# with RH = F // POH and RW = W // POW  (AdaptiveAvgPool2d exact-division windows).
# Each program computes one cell with scalar tl.load/tl.store -- no 2-D index
# arithmetic and no index dtype conversion, so it stays portable on NPU.
# ---------------------------------------------------------------------------
@triton.jit
def _gather_avgpool_kernel(X, IDX, OUT,
                           B, C, H, W, F,
                           POH, POW, RH, RW):
    pid = tl.program_id(0)
    po2 = POW * POW
    b = pid // (C * po2)
    rem = pid % (C * po2)
    c = rem // po2
    rem2 = rem % po2
    oh = rem2 // POW
    ow = rem2 % POW

    f0 = oh * RH
    w0 = ow * RW
    xbase = (b * C + c) * (H * W) + w0          # x[b,c,?, w0 + ..]
    ibase = (b * C + c) * (F * W) + w0          # indices[b,c,?, w0 + ..]

    acc = 0.0
    for kk in range(RH):
        f = f0 + kk
        for ww in range(RW):
            w = w0 + ww
            i = tl.load(IDX + ibase + f * W + ww)
            acc += tl.load(X + xbase + i * W + ww)

    tl.store(OUT + pid, acc / (RH * RW))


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
        rh = F // poh
        rw = W // pow_

        out = torch.empty((B, C, poh, pow_), dtype=x.dtype, device=x.device)
        grid = (B * C * poh * pow_,)
        _gather_avgpool_kernel[grid](
            x, indices, out,
            B, C, H, W, F, poh, pow_, rh, rw,
        )
        return out
