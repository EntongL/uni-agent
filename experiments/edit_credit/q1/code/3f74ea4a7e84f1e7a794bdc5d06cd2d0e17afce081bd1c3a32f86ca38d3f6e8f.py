import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_cs_kernel(X, W, OUT,
                     B, C, R,          # B = dim0, C = num_parameters(dim1), R = numel//(B*C)
                     sx_b, sx_c,        # x strides for dim0 and dim1
                     so_b,              # out stride for dim0 (out contiguous [B, R])
                     eps,
                     BLOCK_C: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_r = tl.program_id(1)

    # x[b, c, r_flat] contiguous-tail offset: base + c*sx_c + r_flat*1
    xb = X + pid_b * sx_b + pid_r
    acc = tl.zeros((), dtype=X.dtype.element_ty)
    for c0 in tl.range(0, C, BLOCK_C):
        cs = c0 + tl.arange(0, BLOCK_C)
        cmask = cs < C
        xv = tl.load(xb + cs * sx_c, mask=cmask, other=0.0)
        wv = tl.load(W + cs, mask=cmask, other=0.0)
        pos = tl.maximum(xv, 0.0)
        neg = tl.minimum(xv, 0.0)
        pv = pos + wv * neg
        acc += tl.sum(pv * pv)
    res = acc / (acc + eps)
    optr = OUT + pid_b * so_b + pid_r
    tl.store(optr, res)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, alpha_init):
        super().__init__()
        self.num_parameters = num_parameters
        self.prelu = nn.PReLU(num_parameters, init=alpha_init)

    def forward(self, x):
        weight = self.prelu.weight
        xc = x.contiguous()
        shp = xc.shape
        B = shp[0]
        C = self.num_parameters
        R = xc.numel() // (B * C)
        rest_shape = shp[2:]

        out = torch.empty((B,) + tuple(rest_shape), device=xc.device, dtype=xc.dtype)

        sx_b = xc.stride(0)
        sx_c = xc.stride(1)
        so_b = R

        BLOCK_C = triton.next_power_of_2(C)
        grid = (B, R)
        _prelu_cs_kernel[grid](xc, weight, out,
                               B, C, R,
                               sx_b, sx_c,
                               so_b,
                               1e-8,
                               BLOCK_C=BLOCK_C)
        return out
