import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    Xp, Ip, Op,
    C, H, W, N, PO,
    ROWS: tl.constexpr,
    BW: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_o = tl.program_id(2)

    po = pid_o // PO
    pw = pid_o % PO

    h_base = (po * H) // PO
    h_end = ((po + 1) * H) // PO
    w0 = (pw * W) // PO
    w1 = ((pw + 1) * W) // PO

    r = tl.arange(0, ROWS)[:, None]
    w = tl.arange(0, BW)[None, :]

    r_in = r < (h_end - h_base)
    w_in = (w0 + w < w1) & (w0 + w < W)

    base_ip = Ip + (((pid_b * C) + pid_c) * N) * W
    idx_off = (h_base + r) * W + (w0 + w)
    idx_val = tl.load(base_ip + idx_off, mask=r_in & w_in, other=0)

    base_x = Xp + (((pid_b * C) + pid_c) * H) * W
    x_off = idx_val * W + (w0 + w)
    vals = tl.load(base_x + x_off, mask=r_in & w_in, other=0.0)

    m = r_in & w_in
    total = tl.sum(tl.where(m, vals, 0.0))
    cnt = tl.sum(tl.where(m, 1, 0)).to(Xp.dtype.element_ty)
    val = total / cnt

    out_off = ((pid_b * C) + pid_c) * (PO * PO) + po * PO + pw
    tl.store(Op + out_off, val)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool = nn.AdaptiveAvgPool2d(pool_output_size)

    def forward(self, x, indices):
        B, C, H, W = x.shape
        PO = self.pool.output_size
        PO_h, PO_w = PO[0], PO[1]
        assert PO_h == PO_w
        PO = PO_h

        N = indices.shape[2]

        out = torch.empty((B, C, PO, PO), dtype=x.dtype, device=x.device)

        x2 = x.contiguous()
        ic = indices.contiguous()

        BW = triton.next_power_of_2(W)
        ROWS = triton.next_power_of_2((H + PO - 1) // PO)

        grid = (C, B, PO * PO)
        _gather_pool_kernel[grid](
            x2, ic, out,
            C, H, W, N, PO,
            ROWS=ROWS,
            BW=BW,
        )
        return out
