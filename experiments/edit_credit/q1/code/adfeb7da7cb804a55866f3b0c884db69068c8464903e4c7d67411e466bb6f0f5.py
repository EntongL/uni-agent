import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_ne_fused(Xp, Xt, LossFlat, MaskFlat, ScalarOut, n_elements, RNELEM, RED_MODE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # RED_MODE: 0 => "none" elementwise out; 1 => mean scalar; 2 => sum scalar.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    x = tl.load(Xp + offs, mask=m, other=0.0)
    y = tl.load(Xt + offs, mask=m, other=0.0)
    d = x - y
    sq = d * d
    neq = (x != y)
    if RED_MODE == 0:
        tl.store(LossFlat + offs, sq, mask=m)
        tl.store(MaskFlat + offs, neq, mask=m)
    else:
        tl.store(MaskFlat + offs, neq, mask=m)
        bacc = tl.sum(tl.where(m, sq, 0.0), 0)
        tl.atomic_add(ScalarOut, bacc)
        if RED_MODE == 1:
            tl.atomic_add(ScalarOut + 1, 1.0)


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        dev = pred.device
        dt = pred.dtype
        total = pred.numel()
        ttotal = target.numel()

        pf = pred.reshape(-1)
        tf = target.reshape(-1)
        mask_flat = torch.empty(ttotal, dtype=torch.bool, device=dev)

        RB = 1024
        grid = (triton.cdiv(total, RB),)

        red = self.reduction
        if red == "none":
            loss_flat = torch.empty(total, dtype=dt, device=dev)
            _mse_ne_fused[grid](pf, tf, loss_flat, mask_flat, loss_flat, total, 0,
                                RED_MODE=0, BLOCK_SIZE=RB)
            loss = loss_flat.reshape(pred.shape)
        else:
            # accumulate sum and count into a 2-elem fp buffer, finalize with tiny host divide (no 2nd triton launch)
            accbuf = torch.zeros(2, dtype=dt, device=dev)
            _mse_ne_fused[grid](pf, tf, accbuf, mask_flat, accbuf, total, 0,
                                RED_MODE=(1 if red == "mean" else 2), BLOCK_SIZE=RB)
            s = accbuf[0]
            if red == "mean":
                cnt = accbuf[1].to(dt)
                loss = (s / cnt).reshape(())
            else:
                loss = s.reshape(())
        mask = mask_flat.reshape(target.shape)
        return loss, mask
