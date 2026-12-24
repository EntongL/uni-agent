import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_none_elementwise(Xp, Xt, SqOut, MaskOut, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    x = tl.load(Xp + offs, mask=m)
    y = tl.load(Xt + offs, mask=m)
    diff = x - y
    sq = diff * diff
    tl.store(SqOut + offs, sq, mask=m)
    tl.store(MaskOut + offs, x != y, mask=m)


@triton.jit
def _final_reduce(Sq, Out, n_elements, MODE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """Reduce already-written sq buffer to scalar mean or sum; single program tree reduce."""
    acc = tl.zeros((BLOCK_SIZE,), dtype=Sq.dtype.element_ty)
    cnt = tl.zeros((1,), dtype=tl.int64)
    nnb = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for i in tl.range(0, nnb):
        offs = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mm = offs < n_elements
        v = tl.load(Sq + offs, mask=mm, other=0.0)
        acc += v
    s = tl.sum(acc, 0)
    cntv = tl.sum((tl.arange(0, BLOCK_SIZE) < 0).to(tl.int64), 0)  # dummy 0
    if MODE == 0:  # mean
        s = s / n_elements
    tl.store(Out, s)


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        pred_c = pred.contiguous()
        target_c = target.contiguous()
        n_elements = pred_c.numel()
        dev = pred_c.device
        dt = pred_c.dtype

        RB = 1024
        nb_full = triton.cdiv(n_elements, RB)
        sq = torch.empty(n_elements, dtype=dt, device=dev)
        mask_flat = torch.empty(n_elements, dtype=torch.bool, device=dev)

        # Elementwise sq-diff + neq mask in Triton (fixed logical grid, no min wrap).
        _mse_none_elementwise[(nb_full,)](pred_c, target_c, sq, mask_flat, n_elements, BLOCK_SIZE=RB)
        mask = mask_flat.view(target_c.shape)

        red = self.reduction
        if red == "none":
            loss = sq.view(pred_c.shape)
            return loss, mask

        # mean / sum scalar reduction of the Triton-produced sq buffer.
        loss_scalar = torch.empty((), dtype=dt, device=dev)
        RB2 = 1024
        nnb2 = triton.cdiv(n_elements, RB2)
        MODE = 0 if red == "mean" else 1
        # single-program tree reduce over sq buffer
        _final_reduce[(1,)](sq, loss_scalar, n_elements, MODE=MODE, BLOCK_SIZE=RB2)
        return loss_scalar, mask


def get_inputs():
    batch_size = 128
    shape = (batch_size, 3, 32, 32)
    return [torch.randn(*shape), torch.randn(*shape)]


def get_init_inputs():
    return ["none"]
