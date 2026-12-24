import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_cs_kernel(X, W, OUT,
                     B, C, R,          # B = dim0, C = num_parameters(dim1), R = prod(shape[2:])
                     sx_b, sx_c, sx_r,  # x strides
                     so_b, so_r,        # out strides (out shape [B, R])
                     eps,
                     BLOCK_C: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_r = tl.program_id(1)

    # base offsets for x[b, c, r] and out[b, r]
    xb = X + pid_b * sx_b + pid_r * sx_r
    # accumulate sum of squares of prelu over channels
    acc = tl.zeros((), dtype=X.dtype.element_ty)
    for c0 in tl.range(0, C, BLOCK_C):
        cs = c0 + tl.arange(0, BLOCK_C)
        cmask = cs < C
        xv = tl.load(xb + cs[:, None] * sx_c, mask=cmask[:, None], other=0.0)
        wv = tl.load(W + cs, mask=cmask, other=0.0)
        # PReLU: max(0,x) + w * min(0,x)
        pos = tl.maximum(xv, 0.0)
        neg = tl.minimum(xv, 0.0)
        pv = pos + wv * neg
        acc += tl.sum(pv * pv)
    denom = acc + eps
    res = acc / denom
    optr = OUT + pid_b * so_b + pid_r * so_r
    tl.store(optr, res)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, alpha_init):
        super().__init__()
        self.num_parameters = num_parameters
        # keep an identical PReLU module so weight values/init match reference exactly
        self.prelu = nn.PReLU(num_parameters, init=alpha_init)

    def forward(self, x):
        weight = self.prelu.weight  # shape [num_parameters]
        x3 = x.contiguous()
        shape = x3.shape
        B = shape[0]
        C = self.num_parameters
        rest = shape[2:]
        R = 1
        for d in rest:
            R = R * d

        out = torch.empty((B,) + tuple(rest), device=x3.device, dtype=x3.dtype)

        sx_b = x3.stride(0)
        sx_c = x3.stride(1)
        # stride for the flattened "r" index == product handled by contiguity:
        # element [b, c, r_flat] where r_flat indexes the contiguous tail.
        sx_r = 1
        # out contiguous [B, R]: strides
        so_b = R
        so_r = 1

        BLOCK_C = triton.next_power_of_2(max(1, C))
        grid = (B, R)
        _prelu_cs_kernel[grid](x3, weight, out,
                               B, C, R,
                               sx_b, sx_c, sx_r,
                               so_b, so_r,
                               1e-8,
                               BLOCK_C=BLOCK_C)
        return out
