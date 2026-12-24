import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(X, IDX, OUT,
                        C, NF, H, W, out_h, out_w,
                        TH: tl.constexpr, TW: tl.constexpr,
                        BN: tl.constexpr, BT: tl.constexpr):
    pid = tl.program_id(0)
    C = C.to(tl.int32)
    NF = NF.to(tl.int32)
    H = H.to(tl.int32)
    W = W.to(tl.int32)
    out_h = out_h.to(tl.int32)
    out_w = out_w.to(tl.int32)

    # out[b,c,oh,ow] linear pid = b*(C*out_h*out_w) + c*(out_h*out_w) + oh*out_w + ow
    ow = pid % out_w
    oh = (pid // out_w) % out_h
    c = (pid // (out_w * out_h)) % C
    b = pid // (out_w * out_h * C)

    xbase = (b * C + c) * H * W
    base_out = ((b * out_h + oh) * out_w + ow) * C + c

    on = tl.arange(0, BN)
    ot = tl.arange(0, BT)
    mask2d = (on[:, None] < TH) & (ot[None, :] < TW)

    # indices[b, c, oh*TH+n, ow*TW+t]
    idxoff = (b * C + c) * NF * W + (oh * TH + on[:, None]) * W + (ow * TW + ot[None, :])
    idx = tl.load(IDX + idxoff, mask=mask2d, other=0)

    # x[b, c, idx, ow*TW+t]
    xoff = xbase + idx * W + (ow * TW + ot[None, :])
    v = tl.load(X + xoff, mask=mask2d, other=0.0)

    s = tl.sum(v)
    avg = s / (TH * TW)
    tl.store(OUT + base_out, avg)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = tuple(pool_output_size)

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        B, C, H, W = x.shape
        NF = indices.shape[2]
        out_h, out_w = self.pool_output_size

        TH = H // out_h
        TW = W // out_w
        BN = triton.next_power_of_2(TH)
        BT = triton.next_power_of_2(TW)

        out = torch.empty((B, C, out_h, out_w), dtype=x.dtype, device=x.device)

        grid = (B * C * out_h * out_w,)
        _gather_pool_kernel[grid](
            x, indices, out,
            C, NF, H, W, out_h, out_w,
            TH=TH, TW=TW, BN=BN, BT=BT,
            num_warps=4,
        )
        return out
