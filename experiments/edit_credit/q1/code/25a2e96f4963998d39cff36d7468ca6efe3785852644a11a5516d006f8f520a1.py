import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_topk_kernel(Xp, Op,
                            k,
                            NROWS, HW,
                            CBLK: tl.constexpr):
    # Each program handles one (b, hw) row over the C dimension.
    # Xp is viewed as (NROWS, C) contiguous where NROWS = B*HW, and within a row the C elements
    # are contiguous ONLY when HW==1. Here we handle the general layout by passing a
    # permuted contiguous (B*HW, C) tensor so row stride is 1 in C.
    row = tl.program_id(0)

    offs_c = tl.arange(0, CBLK)
    xmask = offs_c < CBLK  # C is power of 2 == CBLK exactly when C is pow2; masked anyway
    xvec = tl.load(Xp + row * CBLK + offs_c, mask=xmask, other=float("-inf"))

    xmax = tl.max(xvec, 0)
    exvec = tl.exp(xvec - xmax)
    lse = tl.sum(exvec, 0)
    lse_safe = tl.where(lse > 0.0, lse, 1.0)
    logl = tl.log(lse_safe)
    lsvec = xvec - (xmax + logl)

    # iterative argmax top-k
    for i in tl.range(0, k):
        mx = tl.max(lsvec, 0)
        am = tl.argmax(lsvec, 0)
        tl.store(Op + row * k + i, mx)
        lsvec = tl.where(offs_c == am, float("-inf"), lsvec)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        # x: (B, C, H, W). log_softmax over dim=1 (C) for each (b, hw).
        # Rearrange to (B, HW, C) contiguous so each row is C contiguous logits.
        # permute (B,C,HW) -> (B,HW,C) then contiguous, reshape (B*HW, C)
        xp = x.permute(0, 2, 3, 1).reshape(B * HW, C)
        # make contiguous and pad C to pow2 handled by CBLK; but kernel indexes row*CBLK.
        # So we need the tensor stored with row stride CBLK. Build a padded buffer.
        CBLK = triton.next_power_of_2(max(C, 1))
        if CBLK != C:
            buf = torch.full((B * HW, CBLK), float("-inf"), device=x.device, dtype=x.dtype)
            buf[:, :C] = xp
            Xarg = buf
        else:
            Xarg = xp.contiguous()

        out2d = torch.empty((B * HW, self.k), device=x.device, dtype=x.dtype)
        grid = (B * HW,)
        _logsoftmax_topk_kernel[grid](Xarg, out2d,
                                      self.k, B * HW, HW,
                                      CBLK=CBLK)
        # out2d (B*HW, k) -> (B, HW, k) -> (B, k, H, W)
        out = out2d.reshape(B, HW, self.k).permute(0, 2, 1).reshape(B, self.k, H, W)
        return out
