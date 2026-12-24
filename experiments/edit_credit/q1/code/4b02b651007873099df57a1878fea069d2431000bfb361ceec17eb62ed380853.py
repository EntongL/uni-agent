import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3x3_kern(
    input_ptr, weight_ptr, output_ptr,
    oc, ic, H, W,
    BH: tl.constexpr, BW: tl.constexpr,
):
    pid = tl.program_id(0)
    ocid = tl.program_id(1)
    op = tl.cdiv(H, BH) * tl.cdiv(W, BW)
    b = pid // op
    rem = pid % op
    oy = rem // tl.cdiv(W, BW)
    ox = rem % tl.cdiv(W, BW)
    y0 = oy * BH
    x0 = ox * BW
    y = tl.arange(0, BH)
    x = tl.arange(0, BW)
    ymask = (y0 + y) < H
    xmask = (x0 + x) < W
    omask = ymask[:, None] & xmask[None, :]
    yv = y0 + y
    xv = x0 + x
    acc = tl.zeros((BH, BW), dtype=tl.float32)
    for k in range(ic):
        inptr = input_ptr + ((b * ic + k) * H + (yv - 1)[:, None]) * W + (xv - 1)[None, :]
        inptr = tl.max_contiguous(tl.multiple_of(inptr, 1), 1)
        xw = tl.load(inptr, mask=omask, other=0.0)
        xp1 = tl.load(inptr + 1, mask=omask, other=0.0)
        xp2 = tl.load(inptr + 2, mask=omask, other=0.0)
        xw1 = tl.load(inptr + W, mask=omask, other=0.0)
        xw1p1 = tl.load(inptr + W + 1, mask=omask, other=0.0)
        xw1p2 = tl.load(inptr + W + 2, mask=omask, other=0.0)
        xw2 = tl.load(inptr + 2 * W, mask=omask, other=0.0)
        xw2p1 = tl.load(inptr + 2 * W + 1, mask=omask, other=0.0)
        xw2p2 = tl.load(inptr + 2 * W + 2, mask=omask, other=0.0)
        wptr = weight_ptr + (ocid * ic + k) * 9
        a = tl.load(wptr)
        b2 = tl.load(wptr + 1)
        c = tl.load(wptr + 2)
        d = tl.load(wptr + 3)
        e = tl.load(wptr + 4)
        f = tl.load(wptr + 5)
        g = tl.load(wptr + 6)
        h2 = tl.load(wptr + 7)
        i2 = tl.load(wptr + 8)
        acc += a * xw + b2 * xp1 + c * xp2 + d * xw1 + e * xw1p1 + f * xw1p2 + g * xw2 + h2 * xw2p1 + i2 * xw2p2
    acc = tl.maximum(acc, 0.0)
    optr = output_ptr + ((b * oc + ocid) * H + yv[:, None]) * W + xv[None, :]
    optr = tl.max_contiguous(tl.multiple_of(optr, 1), 1)
    tl.store(optr, acc, mask=omask)


@triton.jit
def _min05_kern(input_ptr, total, BLK: tl.constexpr):
    for lp in range(tl.program_id(0), total, tl.num_programs(0)):
        off = lp * BLK + tl.arange(0, BLK)
        mask = off < total
        x = tl.load(input_ptr + off, mask=mask, other=0.5)
        tl.store(input_ptr + off, tl.minimum(x, 0.5), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.layer_config = layer_config
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding))
        layers.append(nn.ReLU())
        for i in range(layer_config[0]):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding))
            layers.append(nn.ReLU())
        self.seq = nn.Sequential(*layers)
        self.seq.eval()
        self._ow = []
        self._ob = []
        for m in self.seq.modules():
            if isinstance(m, nn.Conv2d):
                self._ow.append(m.weight.data.contiguous())
                self._ob.append(m.bias.data.contiguous() if m.bias is not None else None)
        self.register_parameter('_dummy', torch.nn.Parameter(torch.zeros(1), requires_grad=False))

    def _run(self, x):
        out = x
        for j in range(len(self._ow)):
            w = self._ow[j]
            b = self._ob[j]
            oc = w.shape[0]
            ic = w.shape[1]
            B = out.shape[0]
            H = out.shape[2]
            W = out.shape[3]
            BH = 4
            BW = 8
            hp = (H + BH - 1) // BH
            wp = (W + BW - 1) // BW
            grid = (B * oc * hp * wp, oc)
            _conv3x3_kern[grid](
                out, w, out, oc, ic, H, W,
                BH=BH, BW=BW,
            )
            if b is not None:
                out = out + b[None, :, None, None]
            out = torch.relu(out)
        tot = out.numel()
        BLK = 1024
        grid2 = ((tot + BLK - 1) // BLK,)
        _min05_kern[grid2](out, tot, BLK=BLK)
        return out

    def forward(self, x):
        return self._run(x)
