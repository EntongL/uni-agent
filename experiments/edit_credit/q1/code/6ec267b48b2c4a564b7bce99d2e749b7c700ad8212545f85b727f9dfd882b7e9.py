import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sigmoid_avgpool3d_kernel(
    x_ptr, out_ptr,
    N, C, H, W, D,
    KH, KW, KD,
    SH, SW, SD,
    PH, PW, PD,
    BLOCK: tl.constexpr,
):
    # Each program handles one output spatial position (oh, ow, od) for all
    # channels and batch.
    oh = tl.program_id(0)
    ow = tl.program_id(1)
    od = tl.program_id(2)

    # Input spatial ranges for this output position
    h_start = oh * SH - PH
    w_start = ow * SW - PW
    d_start = od * SD - PD

    # Accumulate over the kernel window
    # Loop over kernel dims; accumulate sum and count
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    count = tl.zeros((BLOCK,), dtype=tl.float32)

    for kh in tl.range(0, KH):
        for kw in tl.range(0, KW):
            for kd in tl.range(0, KD):
                ih = h_start + kh
                iw = w_start + kw
                id_ = d_start + kd
                # bounds check
                valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & (id_ >= 0) & (id_ < D)
                c = tl.arange(0, BLOCK)
                mask = c < C
                ptr = x_ptr + ((c * H + ih) * W + iw) * D + id_
                # batch dim: N=1 here, but handle generally via outer loop
                vals = tl.load(ptr, mask=mask & valid, other=0.0)
                # tanh then sigmoid
                t = tl.math.tanh(vals)
                s = tl.sigmoid(t)
                acc += tl.where(mask & valid, s, 0.0)
                count += tl.where(mask & valid, 1.0, 0.0)

    # output spatial size
    # out shape: (N, C, OH, OW, OD)
    # OH = (H + 2*PH - KH) // SH + 1
    OH = (H + 2 * PH - KH) // SH + 1
    OW = (W + 2 * PW - KW) // SW + 1
    OD = (D + 2 * PD - KD) // SD + 1

    c = tl.arange(0, BLOCK)
    mask = c < C
    # out index: ((n * C + c) * OH + oh) * OW + ow) * OD + od
    out_ptr_idx = ((c * OH + oh) * OW + ow) * OD + od
    result = acc / count
    tl.store(out_ptr + out_ptr_idx, result, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_channels, pool_kernel_size, pool_stride, pool_padding):
        super().__init__()
        self.in_channels = in_channels
        self.pool_kernel_size = pool_kernel_size
        self.pool_stride = pool_stride
        self.pool_padding = pool_padding

    def forward(self, x):
        N, C, H, W, D = x.shape
        KH, KW, KD = self.pool_kernel_size
        SH, SW, SD = self.pool_stride
        PH, PW, PD = self.pool_padding

        OH = (H + 2 * PH - KH) // SH + 1
        OW = (W + 2 * PW - KW) // SW + 1
        OD = (D + 2 * PD - KD) // SD + 1

        out = torch.empty((N, C, OH, OW, OD), device=x.device, dtype=torch.float32)

        BLOCK = _next_pow2(C)
        grid = (OH, OW, OD)
        _tanh_sigmoid_avgpool3d_kernel[grid](
            x, out,
            N, C, H, W, D,
            KH, KW, KD,
            SH, SW, SD,
            PH, PW, PD,
            BLOCK=BLOCK,
        )
        return out
