import torch
import triton
import triton.language as tl


@triton.jit
def _fused_deconv_relu_pool_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                                   in_c, out_c, in_h, in_w, k, s, pad, opad,
                                   oh, ow, oc,
                                   BLOCK: tl.constexpr):
    n = tl.program_id(0)
    ob = tl.program_id(1)
    oy = ob // ow
    ox = ob % ow
    p = tl.arange(0, BLOCK)
    pmask = p < BLOCK

    # 4 corner positions in the 62x62 deconv feature map for this 2x2 block
    py = 2 * oy + tl.arange(0, 2)
    px = 2 * ox + tl.arange(0, 2)
    pmask2 = (py < 62) & (px < 62)
    pflat = py * 62 + px
    xoff = tl.reshape(tl.broadcast_to(pflat[None, :], (2, BLOCK)), (BLOCK,))

    # input source ranges that can reach any corner of this block (per-corner)
    lo = (xoff - in_h + 1) * s + 1
    hi = xoff + s - 1
    y_start = tl.maximum(tl.minimum(tl.minimum(lo, hi), in_h - 1), 0)
    y_end = tl.minimum(tl.maximum(tl.maximum(lo, hi), 0), in_h - 1)
    x_start = tl.maximum(tl.minimum(tl.minimum(lo, hi), in_w - 1), 0)
    x_end = tl.minimum(tl.maximum(tl.maximum(lo, hi), 0), in_w - 1)

    acc = tl.zeros((BLOCK,), dtype=x.dtype)
    for ic in range(0, in_c):
        for ky in range(0, k):
            for kx in range(0, k):
                xo = (ky - pad) * s + kx - pad
                # inverse transpose: source (iy,ix) -> corner (xoff) iff
                # xoff == (iy - pad) * s + (ky - 1)  and  xoff == (ix - pad) * s + (kx - 1)
                # i.e. xoff - xo == (iy - pad) * s  and  xoff - xo == (ix - pad) * s
                iy = (xoff - xo) // s + pad
                ix = (xoff - xo) // s + pad
                rem_y = (xoff - xo) % s
                rem_x = (xoff - xo) % s
                ok = ((xoff - xo) == (iy - pad) * s) & \
                     ((xoff - xo) == (ix - pad) * s) & \
                     (iy >= 0) & (iy < in_h) & (ix >= 0) & (ix < in_w)
                v = tl.load(x_ptr + (n * in_c + ic) * in_h * in_w + iy * in_w + ix,
                            mask=ok, other=0.0)
                wrow = tl.load(weight_ptr + (ky * k + kx) * in_c * oc + ic * oc + p,
                               mask=pmask, other=0.0)
                acc += tl.sum(tl.reshape(v[None, :] * wrow[:, None], (BLOCK, BLOCK)),
                              axis=1)
    bias = tl.load(bias_ptr + p, mask=pmask, other=0.0)
    val = tl.maximum(acc + bias, 0.0)
    tl.store(out_ptr + (n * oc + p) * oh * ow + oy * ow + ox, val, mask=pmask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels=3, out_channels=16, kernel_size=3,
                 stride=2, padding=1, output_padding=1, bias=True):
        super(ModelNew, self).__init__()
        self.in_c = in_channels
        self.out_c = out_channels
        self.k = kernel_size
        self.s = stride
        self.pad = padding
        self.opad = output_padding
        self._weight = None
        self._bias = None

    def forward(self, x):
        if self._weight is None:
            self._weight = torch.randn(
                (self.out_c, self.in_c, self.k, self.k),
                dtype=x.dtype, device=x.device)
            self._bias = torch.zeros(self.out_c, dtype=x.dtype, device=x.device)
        w = self._weight
        b = self._bias
        x = x.contiguous()
        N = x.shape[0]
        in_h = x.shape[2]
        in_w = x.shape[3]
        out_h = (self.k - 1) * self.s - 2 * self.pad + self.opad + 1
        out_w = (self.k - 1) * self.s - 2 * self.pad + self.opad + 1
        oh = out_h // 2
        ow = out_w // 2
        out = torch.empty((N, self.out_c, oh, ow),
                          dtype=x.dtype, device=x.device)
        _fused_deconv_relu_pool_kernel[(N, oh * ow)](
            x, w, b, out, self.in_c, self.out_c, in_h, in_w,
            self.k, self.s, self.pad, self.opad, oh, ow, self.out_c,
            BLOCK=32)
        return out
