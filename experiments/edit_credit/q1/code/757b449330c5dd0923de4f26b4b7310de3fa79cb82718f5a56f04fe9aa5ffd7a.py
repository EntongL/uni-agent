import torch
import triton
import triton.language as tl


@triton.jit
def _conv_transpose2d_kernel(x_ptr, weight_ptr, bias_ptr, tmp_ptr,
                             in_c, out_c, in_h, in_w, k, s, pad, opad,
                             out_h, out_w, oc,
                             BLOCK: tl.constexpr):
    n = tl.program_id(0)
    oc_block = tl.program_id(1)
    oc_off = oc_block * BLOCK + tl.arange(0, BLOCK)
    oc_mask = oc_off < oc

    oh_base = n * out_c * out_h * out_w
    for ky in range(0, k):
        for kx in range(0, k):
            k_off = ky * k + kx
            for ic in range(0, in_c):
                w = tl.load(weight_ptr + k_off * in_c * oc + ic * oc + oc_off,
                            mask=oc_mask, other=0.0)
                x_off = (ky - pad) * s + kx - pad
                y_lo = (x_off - in_h + 1) * s + 1
                y_hi = x_off + s - 1
                y_start = tl.maximum(0, y_lo)
                y_end = tl.minimum(out_h - 1, y_hi)
                x_lo = (x_off - in_w + 1) * s + 1
                x_hi = x_off + s - 1
                x_start = tl.maximum(0, x_lo)
                x_end = tl.minimum(out_w - 1, x_hi)
                for y in range(y_start, y_end + 1):
                    for x in range(x_start, x_end + 1):
                        xval = tl.load(x_ptr + (n * in_c + ic) * in_h * in_w
                                       + y * in_w + x)
                        tl.atomic_add(tmp_ptr + oh_base + oc_off * out_h * out_w
                                      + y * out_w + x,
                                      w * xval, mask=oc_mask)

    b = tl.load(bias_ptr + oc_off, mask=oc_mask, other=0.0)
    tl.store(tmp_ptr + oh_base + oc_off * out_h * out_w, b, mask=oc_mask)


@triton.jit
def _relu_pool_kernel(tmp_ptr, out_ptr, out_c, out_h, out_w,
                      BLOCK: tl.constexpr):
    n = tl.program_id(0)
    oc = tl.program_id(1)
    oh = out_h // 2
    ow = out_w // 2
    base = tmp_ptr + (n * out_c + oc) * out_h * out_w
    obase = out_ptr + (n * out_c + oc) * oh * ow
    for oy in range(0, oh):
        for ox in range(0, ow, BLOCK):
            ox_off = ox + tl.arange(0, BLOCK)
            mask = ox_off < ow
            a = tl.load(base + (2 * oy) * out_w + (2 * ox_off), mask=mask, other=0.0)
            b = tl.load(base + (2 * oy) * out_w + (2 * ox_off) + 1, mask=mask, other=0.0)
            d = tl.load(base + (2 * oy + 1) * out_w + (2 * ox_off), mask=mask, other=0.0)
            e = tl.load(base + (2 * oy + 1) * out_w + (2 * ox_off) + 1, mask=mask, other=0.0)
            m = tl.maximum(tl.maximum(a, b), tl.maximum(d, e))
            tl.store(obase + oy * ow + ox_off, tl.maximum(m, 0.0), mask=mask)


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
        out_h = (self.k - 1) * self.s - 2 * self.pad + self.opad + 1
        out_w = (self.k - 1) * self.s - 2 * self.pad + self.opad + 1
        tmp = torch.zeros((N, self.out_c, out_h, out_w),
                          dtype=x.dtype, device=x.device)
        out = torch.empty((N, self.out_c, out_h // 2, out_w // 2),
                          dtype=x.dtype, device=x.device)
        _conv_transpose2d_kernel[(N, self.out_c // 16)](
            x, w, b, tmp, self.in_c, self.out_c, x.shape[2], x.shape[3],
            self.k, self.s, self.pad, self.opad, out_h, out_w,
            self.out_c, BLOCK=16)
        _relu_pool_kernel[(N, self.out_c)](tmp, out, self.out_c, out_h, out_w,
                                           BLOCK=64)
        return out
