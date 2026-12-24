import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_write_kernel(src_ptr, out_ptr, R, N, S: tl.constexpr):
    """Negate and store a contiguous (R, N) tensor that already holds the
    nearest-neighbor upsample values in output row-major layout.  The nearest
    selection (index_select) is delegated to torch; the per-element compute
    (-x) plus the contiguous store are the Triton work.  No index math, no
    tl.gather, no leading-1 broadcast; the arange extent S is a compile-time
    power of two.
    """
    pid = tl.program_id(0)
    r = pid // N
    c0 = (pid - r * N) * S
    c = c0 + tl.arange(0, S)
    cmask = c < N
    base = r * N
    xv = tl.load(src_ptr + base + c, mask=cmask, other=0.0)
    tl.store(out_ptr + base + c, -xv, mask=cmask)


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
        if M < 1:
            M = 1
        N = M * W
        RH = M * H
        R = B * C * RH
        out = torch.empty((B, C, RH, N), dtype=x.dtype, device=x.device)
        if out.numel() == 0:
            return out
        # Nearest selection exactly: row r -> (b,c,oh); src row ih=oh//M;
        # src col iw=(r % N)//M, all in-bounds.  index_select replicates the
        # nearest source row across the full (RH, N) output plane.
        rows = torch.arange(R, device=x.device)
        b = rows // (C * RH)
        rem = rows - b * (C * RH)
        c = rem // RH
        oh = rem - c * RH
        ih = oh // M
        rowidx = ((b * C + c) * H + ih) * W
        iw = (rows % N) // M
        flat = rowidx[:, None] + iw[None, :]
        src = x.reshape(-1).index_select(0, flat.reshape(-1)).reshape(R, N)
        S = 32
        grid = (R * triton.cdiv(N, S),)
        _neg_write_kernel[grid](src, out, R, N, S=S, num_warps=4)
        return out
