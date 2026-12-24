import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fuse_mse_ne(X, Y, OutFull, Acc, MaskOut, n_elements, MODE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_elements
    x = tl.load(X + offs, mask=valid, other=0.0)
    y = tl.load(Y + offs, mask=valid, other=0.0)
    d = x - y
    sq = d * d
    ne = (x != y)
    if MODE == 0:
        tl.store(OutFull + offs, sq, mask=valid)
    else:
        tl.atomic_add(Acc, tl.sum(tl.where(valid, sq, 0.0)))
    tl.store(MaskOut + offs, ne, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        shape = pred.shape
        n_elements = pred.numel()
        dev = pred.device
        dtype = pred.dtype
        mask = torch.empty(shape, device=dev, dtype=torch.bool)

        if self.reduction == "none":
            mode = 0
            out_full = torch.empty(shape, device=dev, dtype=dtype)
            acc = out_full
        else:
            mode = 1 if self.reduction == "sum" else 2
            out_full = pred
            acc = torch.zeros(1, device=dev, dtype=dtype)

        BLOCK_SIZE = 4096
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _fuse_mse_ne[grid](pred, target, out_full, acc, mask, n_elements, mode, BLOCK_SIZE=BLOCK_SIZE)

        if mode == 0:
            loss = out_full
        elif mode == 1:
            loss = acc.reshape(())
        else:
            loss = (acc / n_elements).reshape(())
        return loss, mask
