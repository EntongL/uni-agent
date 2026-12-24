import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_grid_kernel(
    x_ptr, out_ptr,
    C, H, W,
    CHW, HW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)

    c = pid % C
    h = (pid // C) % H
    w = pid // (C * H)

    # slice (c,h,w): element at dim1 index o is x[o,h,w] = ptr[o*HW + c*HW + h*W + w]
    base = c * HW + h * W + w
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C
    vals = tl.load(x_ptr + (offs * HW + base), mask=mask, other=0)

    # inclusive cumsum along dim1 restricted to slice (c,h,w):
    # incl[o] = sum_{k<=o} x[k,h,w] = torch.cumsum(x,dim=1)[c,o,h,w]
    incl = tl.cumsum(vals, 0)

    # out[c,o,h,w] = incl[o] + (c+h+w);  out dim1-major stride = C*H*W
    out_base = w * CHW + c * HW + h * W
    out = incl + (c + h + w).to(x_ptr.dtype.element_ty)
    tl.store(out_ptr + (offs * CHW + out_base), out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        CHW = C * H * W
        HW = H * W
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (B * C * H * W,)
        _cumsum_grid_kernel[grid](
            x, out,
            C, H, W,
            CHW, HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
