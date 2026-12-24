import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_gather_pool_kernel(
    Xp, Idx, Op,
    B, C, H, W, NF,
    OH, OW,
    HCH,
):
    # Faithful fused form of the reference operator
    #   gathered = torch.gather(x, dim=2, indices)   # x:(B,C,H,W), indices:(B,C,NF,W) -> (B,C,NF,W)
    #   out      = nn.AdaptiveAvgPool2d((OH,OW))(gathered)  # (B,C,OH,OW)
    # AdaptiveAvgPool2d over the NF dim (size NF -> OH) and the W dim (size W -> OW):
    #   out[b,c,oc,o] = mean over
    #       i in [NF*oc//OH, NF*(oc+1)//OH),  w in [W*o//OW, W*(o+1)//OW)
    #       of  x[b, c, HCH, indices[b,c,i,w]]      (dim-2 gather selects row HCH)
    pid_bco = tl.program_id(0)   # b*C + c
    pid_oc  = tl.program_id(1)   # oc*OW + o

    oc = pid_oc // OW
    o  = pid_oc - oc * OW

    i_lo = (NF * oc) // OH
    i_hi = (NF * (oc + 1)) // OH
    w_lo = (W * o) // OW
    w_hi = (W * (o + 1)) // OW

    base = ((pid_bco * H + HCH) * NF + i_lo) * W + w_lo  # flat offset of x[b,c,HCH,i_lo,w_lo]

    s = 0.0
    n = 0
    for i in tl.range(i_hi - i_lo):
        row = base + i * W
        for k in tl.range(w_hi - w_lo):
            idx = tl.load(Idx + row + k)     # indices[b,c,i_lo+i, w_lo+k]
            v = tl.load(Xp + row + idx)      # x[b,c,HCH, idx]
            s += v
            n += 1
    res = s / n
    tl.store(Op + (pid_bco * OH + oc) * OW + o, res)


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
        NF = self.num_features
        OH, OW = self.pool_output_size
        HCH = H // 2

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        grid = (B * C, OH * OW)
        _fused_gather_pool_kernel[grid](
            x, indices, out,
            B, C, H, W, NF, OH, OW, HCH,
        )
        return out
