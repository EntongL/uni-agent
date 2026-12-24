import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_adaptive_avgpool_kernel(
    X_ptr, IDX_ptr, OUT_ptr,
    C, F, H, W,
    oh_out, ow_out,
    N_COH,
    BLOCK_F: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HO: tl.constexpr,
):
    b = tl.program_id(0)
    c_oh = tl.program_id(1)
    ow = tl.program_id(2)

    c = c_oh // oh_out
    oh = c_oh % oh_out

    wbase = oh * W // oh_out
    hbase = ow * H // ow_out
    hend = (ow + 1) * H // ow_out
    hspan = hend - hbase

    offs_f = tl.arange(0, BLOCK_F)
    offs_h = tl.arange(0, BLOCK_H)
    offs_ho = tl.arange(0, BLOCK_HO)

    idx_base = IDX_ptr + ((b * C + c) * F) * W
    xb = X_ptr + (b * C + c) * H * W

    fm = offs_f < F
    hm = offs_ho < hspan

    # out[f, ho] = sum_h x[b,c, idx[f, hbase+h, wbase+ho], wbase+ho] * (idx[f, hbase+h, wbase+ho] == h)
    acc = tl.zeros((BLOCK_F, BLOCK_HO), dtype=tl.float32)
    for hb in range(0, hspan, BLOCK_H):
        habs = hb + offs_h                                   # (BLOCK_H,)
        hmask = habs < hspan
        idx_f_h = tl.load(idx_base + offs_f[:, None] * W
                          + (habs[None, :] + hbase),
                          mask=fm[:, None] & hmask[None, :], other=0)      # (BLOCK_F, BLOCK_H)
        idx_f_ho = tl.load(idx_base + offs_f[:, None] * W
                           + (offs_ho[None, :] + hbase),
                           mask=fm[:, None] & hm[None, :], other=0)        # (BLOCK_F, BLOCK_HO)
        xv = tl.load(xb + idx_f_h * W + (wbase + offs_ho[None, :]),
                     mask=fm[:, None] & hmask[None, :], other=0.0)         # (BLOCK_F, BLOCK_H)
        M = tl.dot(xv, tl.where(idx_f_h[:, :, None] == idx_f_ho[:, None, :],
                                1.0, 0.0))
        acc += M

    out_offs = ((b * C + c) * F + offs_f)[:, None] * W + (wbase + offs_ho)[None, :]
    tl.store(OUT_ptr + out_offs, acc, mask=fm[:, None] & hm[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool = nn.AdaptiveAvgPool2d(pool_output_size)
        self.oh_out, self.ow_out = pool_output_size

    def forward(self, x, indices):
        B, C, H, W = x.shape
        F = self.num_features
        oh_out = self.oh_out
        ow_out = self.ow_out
        x = x.contiguous()
        idx = indices.contiguous()
        out = torch.empty((B, C, F, W), dtype=x.dtype, device=x.device)

        hspan_max = (H + ow_out - 1) // ow_out
        BLOCK_H = max(16, triton.next_power_of_2(max(1, hspan_max)))
        BLOCK_HO = max(16, BLOCK_H)
        BLOCK_F = triton.next_power_of_2(max(16, F))

        grid = (B, C * oh_out, ow_out)
        _gather_adaptive_avgpool_kernel[grid](
            x, idx, out,
            C, F, H, W,
            oh_out, ow_out,
            C * oh_out,
            BLOCK_F=BLOCK_F,
            BLOCK_H=BLOCK_H,
            BLOCK_HO=BLOCK_HO,
        )
        return out
