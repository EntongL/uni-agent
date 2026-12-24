import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused row-wise softmax over the contiguous inner axis (length D1) followed by
# elementwise sigmoid. One program per row; each row is a contiguous memory span.
# All operator math (max/shift/exp/sum/divide/sigmoid) executes here in Triton.
@triton.jit
def _softsig_row_kernel(XR_ptr, OR_ptr, D1, BLOCK_D1: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D1)
    mask = offs < D1
    base = r * D1
    xd = tl.load(XR_ptr + base + offs, mask=mask, other=float('-inf'))
    mx = tl.max(xd, axis=0)
    ex = tl.exp(xd - mx)
    ssum = tl.sum(ex, axis=0)
    smv = ex / ssum
    sigv = tl.sigmoid(smv)
    tl.store(OR_ptr + base + offs, sigv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        dt = x.dtype
        orig_shape = tuple(x.shape)
        nd = x.dim()

        if nd == 2:
            # Common/spec path: (R, D1) already has dim1 as contiguous inner axis.
            d1 = int(orig_shape[1])
            R = int(orig_shape[0])
            xc = x.contiguous()
            out = torch.empty(xc.shape, dtype=dt, device=x.device)
            if R > 0 and d1 > 0:
                _softsig_row_kernel[(R,)](xc, out, d1, BLOCK_D1=int(triton.next_power_of_2(d1)))
            return out

        # General ND: move original dim1 to innermost contiguous axis, run rows, move back.
        moved_c = x.movedim(1, -1).contiguous()
        d1 = int(orig_shape[1])
        lead_shape = [int(orig_shape[i]) for i in list(range(0, 1)) + list(range(2, nd))]
        leading_numel = moved_c.numel() // d1
        xr2d = moved_c.reshape(leading_numel, d1)
        out2d = torch.empty(xr2d.shape, dtype=dt, device=x.device)
        R = int(leading_numel)
        if R > 0 and d1 > 0:
            _softsig_row_kernel[(R,)](xr2d, out2d, d1, BLOCK_D1=int(triton.next_power_of_2(d1)))
        o_nd = out2d.reshape(lead_shape + [d1]).movedim(-1, 1).contiguous()
        return o_nd.to(dt)
