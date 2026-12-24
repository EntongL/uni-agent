import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool3d_cat_kernel(
    x_ptr, out_ptr,
    N, C, H, W, D,
    kH, kW, kD,
    sH, sW, sD,
    pH, pW, pD,
    oH, oW, oD,
    cat_dim,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    od = offs % oD
    rem = offs // oD
    ow = rem % oW
    rem = rem // oW
    oh = rem % oH
    rem = rem // oH
    c = rem % C
    n = rem // C

    ih0 = oh * sH - pH
    iw0 = ow * sW - pW
    id0 = od * sD - pD

    acc = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
    for kh in tl.range(0, kH):
        for kw in tl.range(0, kW):
            for kd in tl.range(0, kD):
                ih = ih0 + kh
                iw = iw0 + kw
                id_ = id0 + kd
                valid = mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & (id_ >= 0) & (id_ < D)
                ptr = x_ptr + ((n * C + c) * H + ih) * W * D + iw * D + id_
                val = tl.load(ptr, mask=valid, other=float('-inf'))
                acc = tl.maximum(acc, val)

    # pool flat index (for reference)
    # out layout depends on cat_dim; write to both cat copies
    if cat_dim == 0:
        # out [2N, C, oH, oW, oD]
        base = ((n * C + c) * oH + oh) * oW * oD + ow * oD + od
        tl.store(out_ptr + base, acc, mask=mask)
        tl.store(out_ptr + base + (N * C * oH * oW * oD), acc, mask=mask)
    elif cat_dim == 1:
        # out [N, 2C, oH, oW, oD]
        base = ((n * (2 * C) + c) * oH + oh) * oW * oD + ow * oD + od
        tl.store(out_ptr + base, acc, mask=mask)
        tl.store(out_ptr + base + (C * oH * oW * oD), acc, mask=mask)
    elif cat_dim == 2:
        # out [N, C, 2oH, oW, oD]
        base = ((n * C + c) * (2 * oH) + oh) * oW * oD + ow * oD + od
        tl.store(out_ptr + base, acc, mask=mask)
        tl.store(out_ptr + base + (oH * oW * oD), acc, mask=mask)
    elif cat_dim == 3:
        # out [N, C, oH, 2oW, oD]
        base = ((n * C + c) * oH + oh) * (2 * oW) * oD + ow * oD + od
        tl.store(out_ptr + base, acc, mask=mask)
        tl.store(out_ptr + base + (oW * oD), acc, mask=mask)
    else:
        # out [N, C, oH, oW, 2oD]
        base = ((n * C + c) * oH + oh) * oW * (2 * oD) + ow * (2 * oD) + od
        tl.store(out_ptr + base, acc, mask=mask)
        tl.store(out_ptr + base + oD, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, cat_dim):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.cat_dim = cat_dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W, D = x.shape
        kH = kW = kD = self.kernel_size
        sH = sW = sD = self.stride
        pH = pW = pD = self.padding
        oH = (H + 2 * pH - kH) // sH + 1
        oW = (W + 2 * pW - kW) // sW + 1
        oD = (D + 2 * pD - kD) // sD + 1

        out_shape = [N, C, oH, oW, oD]
        out_shape[self.cat_dim] = 2 * out_shape[self.cat_dim]
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        total = N * C * oH * oW * oD
        BLOCK = 256
        num_blocks = (total + BLOCK - 1) // BLOCK
        _maxpool3d_cat_kernel[(num_blocks,)](
            x, out, N, C, H, W, D,
            kH, kW, kD, sH, sW, sD, pH, pW, pD,
            oH, oW, oD, self.cat_dim, total,
            BLOCK=BLOCK,
        )
        return out
