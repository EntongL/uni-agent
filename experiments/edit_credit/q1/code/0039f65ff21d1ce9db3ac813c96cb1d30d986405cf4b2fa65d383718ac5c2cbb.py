import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_cumsum_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                         B, Ci, H, W, Co, H2, W2, KH, KW, SY, SX, PY, PX, HW,
                         BM: tl.constexpr, CI: tl.constexpr):
    pid = tl.program_id(0)
    nb = tl.cdiv(B, BM)
    for m0 in tl.range(pid, nb, tl.num_programs(0)):
        m_base = m0 * BM
        m = m_base + tl.arange(0, BM)
        m_mask = m < B
        for oy in tl.range(0, H2):
            for ox in tl.range(0, W2):
                hw = oy * W2 + ox
                for c0 in tl.range(0, Co):
                    oc = c0
                    acc = tl.zeros((BM, CI), tl.float32)
                    for ky in tl.range(0, KH):
                        iy = oy * SY + ky - PY
                        iy_ok = (iy >= 0) & (iy < H)
                        iyc = tl.where(iy_ok, iy, 0)
                        for kx in tl.range(0, KW):
                            ix = ox * SX + kx - PX
                            ix_ok = (ix >= 0) & (ix < W)
                            ixc = tl.where(ix_ok, ix, 0)
                            ok_s = (iy_ok & ix_ok)
                            for ci in tl.static_range(CI):
                                xp = x_ptr + (m * CI + ci) * H * W + iyc * W + ixc
                                xv = tl.load(xp, mask=m_mask, other=0.0).to(tl.float32)
                                xv = tl.where(ok_s, xv, 0.0)
                                wp = w_ptr + (oc * CI + ci) * KH * KW + ky * KW + kx
                                wv = tl.load(wp)
                                acc += xv * wv
                    bv = tl.load(b_ptr + oc)
                    tl.store(out_ptr + (m * Co + oc) * HW + hw, acc + bv, mask=m_mask)
                s0 = tl.load(out_ptr + m * Co * HW + hw)
                s = s0
                tl.store(out_ptr + m * Co * HW + hw, s, mask=m_mask)
                for oc in tl.range(1, Co):
                    v = tl.load(out_ptr + (m * Co + oc) * HW + hw, mask=m_mask, other=0.0)
                    s += v
                    tl.store(out_ptr + (m * Co + oc) * HW + hw, s, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias_shape = bias_shape
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        B, Ci, H, W = x.shape
        Co = self.out_channels
        K = self.kernel_size
        SY = SX = self.stride
        PY = PX = self.padding
        H2 = H * SY - 2 * PY + K + self.output_padding
        W2 = W * SX - 2 * PX + K + self.output_padding
        HW = H2 * W2
        dev = x.device
        w2d = self.conv_transpose.weight.permute(0, 2, 3, 1).contiguous().float()
        b1d = self.bias.reshape(-1).float().contiguous()
        out32 = torch.empty((B, Co, H2, W2), dtype=torch.float32, device=dev)
        BM = 16
        grid = (triton.cdiv(B, BM),)
        _convT_cumsum_kernel[grid](x, w2d, b1d, out32,
                                   B, Ci, H, W, Co, H2, W2, K, K, SY, SX, PY, PX, HW,
                                   BM=BM, CI=Ci, num_warps=4)
        return out32.to(x.dtype)
