import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_2d(x_ptr, out_ptr, B, C, H, W, M):
    """Nearest 2D upsample by integer scale M on (B, C, H, W) + negation.

    One program per output row (b, c, oh).  Reads the nearest input row
    (b, c, oh // M) and scatters its W values to the M*N contiguous output
    columns [oh*N, oh*N + N).  Single contiguous tl.load / tl.store.
    """
    pid = tl.program_id(0)
    b = pid // (C * (M * H))
    rem = pid - b * (C * (M * H))
    c = rem // (M * H)
    oh = rem - c * (M * H)

    N = M * W

    ih = oh // M
    src_row = (b * C + c) * (H * W) + ih * W

    col = tl.arange(0, N)
    xk = x_ptr + src_row + (oh % M) * W + col // M
    xv = tl.load(xk)

    out_row = (b * C + c) * (M * H) * N + oh * N
    tl.store(out_ptr + out_row + col, -xv)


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
        out = torch.empty((B, C, M * H, M * W), dtype=x.dtype, device=x.device)
        if out.numel() > 0:
            _upsample_neg_2d[(B * C * (M * H),)](
                x, out, B, C, H, W, M,
                num_warps=8,
            )
        return out
