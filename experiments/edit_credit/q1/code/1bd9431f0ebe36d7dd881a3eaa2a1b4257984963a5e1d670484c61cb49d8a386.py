import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    Xp, Ip, Op,
    C, H, W, N, PO,
    BLOCK_W: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_o = tl.program_id(2)

    # pid_o linearizes (po, pw) over the PO x PO pool grid
    po = pid_o // PO
    pw = pid_o % PO

    # base row in gathered feature map: po*H//PO
    h_base = (po * H) // PO
    # input column window: [pw*W//PO, (pw+1)*W//PO)
    w0 = (pw * W) // PO

    # input rows contributing to this output cell: [h_base, (po+1)*H//PO)
    h_end = ((po + 1) * H) // PO

    w_idx = w0 + tl.arange(0, BLOCK_W)
    w_in = w_idx < W

    # gather row offsets for this (b,c) across the input-row window
    # ip[b,c,n,w] with n in [h_base, h_end), row stride = N
    base_ip = Ip + (((pid_b * C) + pid_c) * N) * W
    acc = tl.zeros((BLOCK_W,), dtype=Xp.dtype.element_ty)
    for n in range(h_base, h_end):
        row_off = tl.load(base_ip + n * W + w_idx, mask=w_in, other=0)
        xp = Xp + (((pid_b * C) + pid_c) * H + row_off) * W + w_idx
        vals = tl.load(xp, mask=w_in, other=0.0)
        acc += vals

    count = h_end - h_base
    # sum over the valid columns of this cell (W == PO*PO*W//PO, all valid here)
    total = tl.sum(acc, axis=0)
    denom = (count * (W // PO)).to(Xp.dtype.element_ty)
    val = total / denom

    # output cell at (b, c, po, pw), flat channel/height/width layout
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

        BLOCK_W = triton.next_power_of_2(W)

        grid = (C, B, PO * PO)
        _gather_pool_kernel[grid](
            x2, ic, out,
            C, H, W, N, PO,
            BLOCK_W=BLOCK_W,
        )
        return out
