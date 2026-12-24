import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_glu_kernel(X, Out,
                      B, C, H, W,
                      BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs; each loops over contiguous tiles of the
    # flattened tensors.  Every load/store is a contiguous run of floats and
    # stays in-bounds (no strided or cross-batch accesses), which avoids the
    # scattered-element corruption seen with per-row strided loads on the NPU.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    HW = H * W
    CHW = C * HW
    total = B * C * HW

    offs = tl.arange(0, BLOCK_SIZE)

    for start in range(pid * BLOCK_SIZE, total, nprog * BLOCK_SIZE):
        mask = (start + offs) < total

        # a = log1p(x[batch, c, hw, :])  -> flat index  batch*2CHW + c*HW + hw
        a = tl.load(X + start, mask=mask, other=0.0)

        # b = log1p(x[batch, C + c, hw, :])  -> flat index  batch*2CHW + (C+c)*HW + hw
        #     = start + CHW  (always in-bounds: max start+CHW < 2CHW*B)
        b = tl.load(X + start + CHW, mask=mask, other=0.0)

        a = tl.log(a + 1.0)
        b = tl.log(b + 1.0)
        out = a * tl.sigmoid(b)

        tl.store(Out + start, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        B, C2, H, W = x.shape
        C = C2 // 2
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        grid = (256,)
        _log1p_glu_kernel[grid](x, out, B, C, H, W, BLOCK_SIZE=triton.next_power_of_2(W))
        return out
