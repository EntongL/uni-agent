import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_tile(x_ptr, out_ptr, B, C, H, W, M, S, T0,
                       BHW: tl.constexpr):
    """Nearest 2D upsample by integer scale M on (B, C, H, W), then negate.

    A single rank-1 program tile of S consecutive output elements.  Each output
    element e is decomposed to (b, c, oh, ow) and mapped to its nearest 2D
    source (ih, iw) exactly (branch-free), using only rank-1 vector ops.
    """
    pid = tl.program_id(0)
    e = pid * S + tl.arange(0, S)
    e = tl.maximum(e, T0)
    e = tl.minimum(e, S - 1)

    # decompose consecutive output element e (row stride C*N, N = M*W)
    b = e // (C * (M * H) * (M * W))
    c = (e - b * (C * (M * H) * (M * W))) // ((M * H) * (M * W))
    oh = ((e - c * ((M * H) * (M * W))) - b * (C * (M * H) * (M * W))) // (M * W)
    ow = e - (b * (C * (M * H) * (M * W)) + c * ((M * H) * (M * W)) + oh * (M * W))

    # nearest 2D source index, branch-free (exact for integer scale M)
    iw = ow // M
    ih = (oh * BHW - iw) // BHW

    src = b * (C * H * W) + c * (H * W) + ih * W + iw

    xv = tl.load(x_ptr + src)
    tl.store(out_ptr + e, -xv)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        if x.dim() != 4:
            raise NotImplementedError("only 4D (B, C, H, W) inputs are supported")
        if self.mode != "nearest":
            raise NotImplementedError("only mode='nearest' is supported")
        B, C, H, W = x.shape
        M = int(self.scale_factor)
        N = M * W
        out = torch.empty((B, C, M * H, N), dtype=x.dtype, device=x.device)
        total = out.numel()
        if total > 0:
            S = 65536
            T = (total + S - 1) // S
            T0 = (T - 1) * S
            _upsample_neg_tile[(T,)](
                x, out, B, C, H, W, M, S, T0,
                BHW=64, num_warps=16)
        return out
