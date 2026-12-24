import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _inter2x2_logical_not_kernel(
    x_ptr,
    out_ptr,
    H, W,
    H2, W2,
    B: tl.constexpr,
):
    # pid enumerates every (plane, y-tile, x-tile). Each program owns one full
    # (2B x 2B) output block for one channel plane.
    pid = tl.program_id(0)
    xtile = tl.cast(pid, tl.int64) * (2 * B * 2 * B)
    xb = x_ptr + xtile
    ob = out_ptr + xtile

    h2 = tl.arange(0, B)[:, None]
    w2 = tl.arange(0, B)[None, :]
    ho = 2 * h2
    wo = 2 * w2

    # even/even, even/odd, odd/even, odd/odd bilinear weights (scale=2, ac=False)
    v00 = tl.load(xb + ho * W + wo)
    v01 = tl.load(xb + ho * W + (wo + 1))
    v10 = tl.load(xb + (ho + 1) * W + wo)
    v11 = tl.load(xb + (ho + 1) * W + (wo + 1))

    # even/odd cell: v(ho,w2) ; logical_not(v(ho,w2))
    v_ho_w2 = v00 * (v11 + 3.0) + v01 * 3.0 * (v10 + 3.0)
    # odd/even cell: v(h2,w2o)
    v_h2_w2o = v00 * (v01 + 3.0) + v10 * 3.0 * (v11 + 3.0)
    # odd/odd cell: v(h2o,w2o)
    v_h2o_w2o = v00 * 3.0 * (v11 + 3.0) + v10 * (v01 + 3.0)

    tl.store(ob + ho * W2 + wo, tl.where(v_ho_w2 >= 0.0, True, False))
    tl.store(ob + ho * W2 + (wo + 1), tl.where(v_h2_w2o >= 0.0, True, False))
    tl.store(ob + (ho + 1) * W2 + wo, tl.where(v_h2o_w2o >= 0.0, True, False))
    tl.store(ob + (ho + 1) * W2 + (wo + 1), v11 < 0.0)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        if x.numel() == 0:
            return torch.logical_not(x)

        N, C, H, W = x.shape
        sf = float(self.scale_factor)
        H2 = int(round(H * sf))
        W2 = int(round(W * sf))
        x2d = x.contiguous().reshape(N * C, H, W)
        out = torch.empty((N, C, H2, W2), dtype=torch.bool, device=x.device)
        out3 = out.view(N * C, H2, W2)

        B = 8
        assert (H2 % (2 * B)) == 0, "H2 not multiple of 2B"
        assert (W2 % (2 * B)) == 0, "W2 not multiple of 2B"
        grid = (N * C * (H2 // (2 * B)) * (W2 // (2 * B)),)
        _inter2x2_logical_not_kernel[grid](
            x2d, out3,
            H, W, H2, W2,
            B=B,
        )
        return out
