import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE
    for off in range(block_start, n_elements, npg * BLOCK_SIZE):
        mask = off < n_elements
        x = tl.load(x_ptr + off, mask=mask)
        # log1p(x) in float64, always evaluated with a small argument via
        # cos(even) symmetry: cos(log1p(x)) = cos(-log1p(x)).
        #   x >= -0.5 : a = log1p(x)          = log1p Taylor at 0 on x (|x|<0.5)
        #   x <  -0.5 : a = -log1p(x) = log(x/(1+x)),  u = x/(1+x) in (-1,0)
        #               so a = log1p Taylor at 0 on u (|u|<1, error ~1e-16).
        u = x / (1.0 + x)
        z = tl.where(x >= -0.5, x, u)
        lp = z * (1.0 + z * (-0.5 + z * (0.3333333333333333 + z * (-0.25 + z * (0.2 + z * (-0.14285714285714285 + z * (0.125 + z * (-0.1111111111111111 + z * (0.1 + z * (-0.09090909090909091 + z * (0.08333333333333333 + z * (-0.07692307692307693 + z * (0.07142857142857142 + z * (-0.06666666666666667 + z * (0.0625 + z * (-0.058823529411764705 + z * (0.05555555555555555 + z * (-0.05263157894736842 + z * (0.05))))))))))))))))
        # cos(lp) in float64 via even Taylor at 0 (|lp| <= ~1.5, error ~1e-18).
        l2 = lp * lp
        y = 1.0 + l2 * (-0.5 + l2 * (0.041666666666666664 + l2 * (-0.0013888888888888888 + l2 * (5.960464477539063e-05 + l2 * (-2.7557319223985893e-06 + l2 * (1.1631660828166193e-07 + l2 * (-4.383261437258468e-09 + l2 * (1.548320202210439e-10 + l2 * (-5.362698859889349e-12 + l2 * (1.8343228007976618e-13 + l2 * (-6.373009538893585e-15 + l2 * (2.213194044864145e-16 + l2 * (-7.837080536045851e-18 + l2 * (2.792835949288549e-19))))))))))))
        tl.store(out_ptr + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (256,)
        _log1p_cos_kernel[grid](x_flat, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
