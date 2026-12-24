import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_ne_fused(Xp, Xt, LossDst, MaskFlat, n_elements, RED_MODE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # RED_MODE: 0 => "none": store elementwise sq into LossDst and neq into MaskFlat.
    #           1 => mean scalar into LossDst[0]; 2 => sum scalar into LossDst[0].
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    x = tl.load(Xp + offs, mask=m, other=0.0)
    y = tl.load(Xt + offs, mask=m, other=0.0)
    d = x - y
    sq = d * d
    neq = (x != y)
    tl.store(MaskFlat + offs, neq, mask=m)
    if RED_MODE == 0:
        tl.store(LossDst + offs, sq, mask=m)
    else:
        bacc = tl.sum(tl.where(m, sq, 0.0), 0)
        tl.atomic_add(LossDst, bacc)
        if RED_MODE == 1:
            tl.atomic_add(LossDst + 1, 1.0)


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

        red = self.reduction
        red_mode = 0 if red == "none" else (1 if red == "mean" else 2)
        if red_mode == 0:
            loss_dst = torch.empty(total, dtype=dt, device=dev)
        else:
            loss_dst = torch.zeros(2, dtype=dt, device=dev)

        RB = 1024
        grid = (triton.cdiv(total, RB),)
        _mse_ne_fused[grid](pf, tf, loss_dst, mask_flat, total, RED_MODE=red_mode, BLOCK_SIZE=RB)

        if red_mode == 0:
            loss = loss_dst.reshape(pred.shape)
        elif red_mode == 1:
            loss = (loss_dst[0] / loss_dst[1].to(dt)).reshape(())
        else:
            loss = loss_dst[0].reshape(())
        mask = mask_flat.reshape(target.shape)
        return loss, mask
