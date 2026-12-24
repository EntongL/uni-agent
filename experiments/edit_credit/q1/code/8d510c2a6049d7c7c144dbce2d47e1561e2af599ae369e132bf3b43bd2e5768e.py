import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_adaptive_avgpool_kernel(
    X, IDX, OUT,
    HW, W, NH, NW,
    C,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_bc = tl.program_id(2)

    n = pid_m * BH + tl.arange(0, BH)
    m = pid_n * BW + tl.arange(0, BW)

    # gather dim == height. out[b,c,h,w] = avg_{x in H//NH} x[b,c, idx0, x]
    #   idx0 = (h % NH) + W * ((w + NW - 1) // NW)
    # adaptive avgpool 32x32 -> NH x NW ; NH*NW == HW == num_features
    idx0 = pid_m * NW + pid_n
    idx1 = tl.math.floor((idx0 + NW - 1) / NW).to(tl.int32)
    idx2 = (pid_m % NH) + idx1 * W

    x_base = X + (pid_bc * HW + idx2) * W
    idx_base = IDX + pid_bc * HW * W

    rmask = (n < HW) & (m < W)
    off = x_base + n * W + m
    idx_off = idx_base + n * W + m

    acc = tl.zeros((BH, BW), dtype=X.dtype.element_ty)
    for c in tl.static_range(C):
        xv = tl.load(off + c * HW * W, mask=rmask, other=0.0)
        iv = tl.load(idx_off + c * HW * W, mask=rmask, other=0).to(tl.int32)
        acc += xv * iv

    # out layout: [B, C, NH, NW], element (b,c,pid_m,pid_n)
    out_off = pid_bc * HW * W + pid_m * W + m
    tl.store(OUT + out_off, acc, mask=(m < W))


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool = nn.AdaptiveAvgPool2d(pool_output_size)
        self.NH = pool_output_size[0]
        self.NW = pool_output_size[1]

    def forward(self, x, indices):
        B, C, H, W = x.shape
        HW = self.num_features
        NH, NW = self.NH, self.NW
        BH = triton.next_power_of_2(HW)
        BW = triton.next_power_of_2(W)
        out = torch.empty((B, C, NH, NW), device=x.device, dtype=x.dtype)
        grid = (NH, NW, B * C)
        _gather_adaptive_avgpool_kernel[grid](
            x, indices, out,
            HW, W, NH, NW,
            C,
            BH=BH,
            BW=BW,
        )
        return out
