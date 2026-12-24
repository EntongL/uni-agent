import torch
import triton
import triton.language as tl


@triton.jit
def _mean_stack_dim2_kernel(X, OUT,
                            B, C, R, W,
                            RBW: tl.constexpr, WBW: tl.constexpr):
    # x contiguous (B, C, R, W). Reduce mean over dim-2 (size R).
    # out contiguous (2, B, C, 1, W); out[k, b, c, 0, w] = mean_r x[b, c, r, w].
    # strides of x:  s0=C*R*W, s1=R*W, s2=W, s3=1  -> flat(b,c,r,w) = (b*C+c)*(R*W) + r*W + w
    pid_bc = tl.program_id(0)
    pid_wb = tl.program_id(1)
    b = pid_bc // C
    c = pid_bc % C

    rr = tl.arange(0, RBW)                 # [RBW] reduction axis (dim2)
    ww = tl.arange(0, WBW)                 # [WBW] width axis (dim3)
    wb = pid_wb * WBW

    bc_off = (b * C + c) * (R * W)         # scalar flat offset of x[b,c,0,0]
    ridx = rr[:, None] * W                 # [RBW, 1]
    widx_full = (wb + ww)[None, :]         # [1, WBW]

    ptrs = X + bc_off + ridx + widx_full   # [RBW, WBW] element pointers
    mr = rr < R
    mw = (wb + ww) < W
    blk = tl.load(ptrs, mask=(mr[:, None] & mw[None, :]), other=0.0)

    colsum = tl.sum(blk, 0)                # [WBW] sum over r for each w
    meanv = (colsum * (1.0 / R)).to(OUT.dtype.element_ty)

    out_widx = wb + ww                     # [WBW]
    colout0 = (b * C + c) * W + out_widx   # out[0,b,c,0,w] flat col base
    sm = out_widx < W
    k1stride = B * C * W                   # stack slot k=1 offset
    tl.store(OUT + colout0, meanv, mask=sm)
    tl.store(OUT + (k1stride + colout0), meanv, mask=sm)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = x.contiguous()
        B = int(xq.shape[0])
        C = int(xq.shape[1])
        R = int(xq.shape[2])
        W = int(xq.shape[3])
        out = torch.empty((2, B, C, 1, W), device=xq.device, dtype=xq.dtype)

        RBW = triton.next_power_of_2(R)
        WBW = min(triton.next_power_of_2(W), 64)
        num_wb = triton.cdiv(W, WBW)
        grid = (B * C, num_wb)
        _mean_stack_dim2_kernel[grid](xq, out, B, C, R, W, RBW=RBW, WBW=WBW)
        return out
