import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_adaptive_avgpool_kernel(
    X_ptr, IDX_ptr, OUT_ptr,
    C, F, H, W,
    oh_out, ow_out,
    BF: tl.constexpr,
    BK: tl.constexpr,
    BO: tl.constexpr,
    BW: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)

    bf = tl.arange(0, BF)
    bk = tl.arange(0, BK)
    bo = tl.arange(0, BO)
    bw = tl.arange(0, BW)

    h = bk // W
    w = bk % W
    wmask = w < W

    xbc = X_ptr + (b * C + c) * H * W
    ibc = IDX_ptr + (b * C + c) * F * W

    idx = tl.load(ibc + bf[:, None] * W + h[None, :] * W + w[None, :],
                  mask=(bf[:, None] < F) & wmask[None, :], other=0)        # (BF, BK)
    A = tl.load(xbc + idx * W + w[None, :],
                mask=(bf[:, None] < F) & wmask[None, :], other=0.0)        # (BF, BK)
    M = (idx == h[None, :]).to(tl.float32)
    S = tl.dot(A, M)                                                       # (BF, BO)

    acc = tl.zeros((BF, BO), dtype=tl.float32)
    for oh in tl.range(0, oh_out):
        ohbase = oh * W // oh_out
        ohend = (oh + 1) * W // oh_out
        owspan = ohend - ohbase
        for ow in tl.range(0, ow_out):
            wbase = ow * W // ow_out
            hend = (ow + 1) * H // ow_out
            hspan = hend - ow * H // ow_out
            col = ohbase + owspan * bo
            sel = tl.load(ibc + bf[:, None] * W + h[None, :] * W + (wbase + bo[None, :]),
                          mask=(bf[:, None] < F) & (bo[None, :] < owspan), other=0)
            sel2 = tl.sum(tl.where(bw[None, None, :] == sel[:, :, None], S[:, None, :], 0.0), 2)
            acc += tl.where((bo[:, None] < owspan), sel2 / (float(hspan) * float(owspan)), 0.0)

    tl.store(OUT_ptr + (b * C + c) * F * W + bf[:, None] * W + bo[None, :],
             acc, mask=(bf[:, None] < F) & (bo[None, :] < W))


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

        BF = triton.next_power_of_2(max(16, F))
        BK = F * W
        BO = triton.next_power_of_2(max(16, W))
        BW = triton.next_power_of_2(max(16, W))

        grid = (B, C)
        _gather_adaptive_avgpool_kernel[grid](
            x, idx, out,
            C, F, H, W,
            oh_out, ow_out,
            BF=BF, BK=BK, BO=BO, BW=BW,
        )
        return out
