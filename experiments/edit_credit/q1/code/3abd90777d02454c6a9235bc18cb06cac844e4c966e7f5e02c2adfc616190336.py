import torch
import torch.nn as nn
import triton
import triton.language as tl


# Conv2d(in=3,out=16,k=3,s=1,p=1,bias=True) + self.bias + sigmoid + min over channel dim.
# Fused single pass. Grid of fixed 256 programs loops over flattened output positions.
# nn.Conv2d default bias=True -> conv output = F.conv2d(x,w,conv.bias) + self.bias.
# Zero-padding handled via masked loads (hh/ww outside [0,H)x[0,W) contribute 0).
# Reduction order (ic outer, kh, kw inner; kw fastest) mirrors CANN im2col GEMM order.
# All math in fp32 to match the NPU conv precision regime.


@triton.jit
def _fused_conv_sigmin_kernel(
    x_ptr, w_ptr, cbias_ptr, bias_ptr, out_ptr,
    B_, IC_, OC_, H_, W_, OH_, OW_,
    ST_, PAD_,
    TOTAL,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for idx in tl.range(pid, TOTAL, nprog):
        ow = idx % OW_
        t = idx // OW_
        oh = t % OH_
        b = t // OH_

        base_x_b = b * IC_ * H_ * W_
        best = float("inf")

        for ko in tl.static_range(16):
            acc = tl.zeros((), dtype=tl.float32)
            for ic in tl.static_range(3):
                for kh in tl.static_range(3):
                    for kw in tl.static_range(3):
                        hh = oh * ST_ + kh - PAD_
                        ww = ow * ST_ + kw - PAD_
                        ok = (hh >= 0) & (hh < H_) & (ww >= 0) & (ww < W_)
                        wval = tl.load(w_ptr + ((ko * IC_ + ic) * 3 + kh) * 3 + kw)
                        xval = tl.load(x_ptr + base_x_b + ((ic * H_ + hh) * W_ + ww),
                                       mask=ok, other=0.0)
                        acc += xval * wval
            cval = tl.load(cbias_ptr + ko)
            bval = tl.load(bias_ptr + ko)
            s = tl.sigmoid(acc + cval + bval)
            best = tl.minimum(best, s)

        tl.store(out_ptr + idx, best)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        Bsz = x.shape[0]
        ICz = x.shape[1]
        Hz = x.shape[2]
        Wz = x.shape[3]
        OCz = self.conv.out_channels
        KH = self.conv.kernel_size[0]
        STz = self.conv.stride[0]
        PADz = self.conv.padding[0]
        OH = (Hz + 2 * PADz - KH) // STz + 1
        OW = (Wz + 2 * PADz - KH) // STz + 1

        x = x.contiguous()
        w = self.conv.weight
        cbias = self.conv.bias
        bias = self.bias

        out = torch.empty((Bsz, OH, OW), device=x.device, dtype=x.dtype)
        TOTAL = Bsz * OH * OW

        _fused_conv_sigmin_kernel[(256,)](
            x, w, cbias, bias, out,
            Bsz, ICz, OCz, Hz, Wz, OH, OW,
            STz, PADz,
            TOTAL,
        )
        return out
