import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _l2_normalize_dim1_kernel(x_ptr, out_ptr, N, C, HW, BLOCK_C: tl.constexpr):
    # L2-normalize over dim=1 (channels) of an NCHW tensor, matching
    # torch.nn.functional.normalize(x, p=2, dim=1):
    #   out[n, c, hw] = x[n, c, hw] / ||x[n, :, hw]||_2
    # NCHW: element (n, c, hw) is at n*C*HW + c*HW + hw (channels are HW-strided).
    # One program per spatial position (n, hw). BLOCK_C >= C covers all channels.
    # x.dtype (fp16/bf16/fp32) is used throughout, matching torch F.normalize.
    pid = tl.program_id(0)
    n = pid // HW
    hw = pid % HW
    base = n * C * HW + hw

    offs = tl.arange(0, BLOCK_C)
    cmask = offs < C

    # contiguous per-position loads: x[n, c, hw] for c in [0, C)
    val = tl.load(x_ptr + base + offs * HW + hw, mask=cmask, other=0.0)
    ssq = tl.sum(val * val)
    rnorm = 1.0 / tl.sqrt(ssq + 1e-12)

    tl.store(out_ptr + base + offs * HW + hw, val * rnorm, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        # PReLU exactly as the reference (same nn.PReLU module + same autocast/AMP
        # context, so the weight's bf16 rounding matches bit-for-bit). num_parameters=1
        # -> a single scalar weight, so PReLU is elementwise max(x, w*x).
        p = self.prelu(x).contiguous()
        N, C, H, W = p.shape
        HW = H * W

        out = torch.empty_like(p)
        _l2_normalize_dim1_kernel[(N * HW,)](
            p, out, N, C, HW, BLOCK_C=triton.next_power_of_2(C),
        )
        return out
