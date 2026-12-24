import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_maxpool2d_kernel(
    x_ptr,
    out_ptr,
    C, H, W,
    OH, OW,
    N_BCO,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    # each program strides over the (b, c, oh) index space (size N_BCO)
    for bco in range(pid, N_BCO, nprog):
        oh = bco % OH
        tmp = bco // OH
        c = tmp % C
        b = tmp // C

        base = ((b * C + c) * H) * W
        out_base = ((b * C + c) * OH + oh) * OW

        r0 = oh * 2
        r1 = oh * 2 + 1

        # loop over ow in tiles of BLOCK_W
        for ow0 in range(0, OW, BLOCK_W):
            ow = ow0 + tl.arange(0, BLOCK_W)
            mask = ow < OW

            c0 = ow * 2
            c1 = ow * 2 + 1

            v00 = tl.load(x_ptr + base + (r0 * W + c0), mask=mask)
            v01 = tl.load(x_ptr + base + (r0 * W + c1), mask=mask)
            v10 = tl.load(x_ptr + base + (r1 * W + c0), mask=mask)
            v11 = tl.load(x_ptr + base + (r1 * W + c1), mask=mask)

            # hardtanh clamp to [-1, 1]
            v00 = tl.minimum(tl.maximum(v00, -1.0), 1.0)
            v01 = tl.minimum(tl.maximum(v01, -1.0), 1.0)
            v10 = tl.minimum(tl.maximum(v10, -1.0), 1.0)
            v11 = tl.minimum(tl.maximum(v11, -1.0), 1.0)

            m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))

            tl.store(out_ptr + out_base + ow, m, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        OH = H // 2
        OW = W // 2
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        N_BCO = B * C * OH
        BLOCK_W = 128
        grid = (256,)
        _hardtanh_maxpool2d_kernel[grid](
            x, out, C, H, W, OH, OW, N_BCO,
            BLOCK_W=BLOCK_W,
        )
        return out
