import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_fused_kernel(
    pred_ptr, target_ptr, sq_ptr, mask_ptr, scalarp,
    total_elements, NEED_STORE_SQ: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < total_elements
    p = tl.load(pred_ptr + offs, mask=m)
    t = tl.load(target_ptr + offs, mask=m)
    diff = p - t
    sq = diff * diff
    ne = (p != t)
    if NEED_STORE_SQ:
        tl.store(sq_ptr + offs, sq, mask=m)
    tl.store(mask_ptr + offs, ne, mask=m)
    # grid-wide scalar accumulation of the (masked) squared terms
    tile_sum = tl.sum(tl.where(m, sq, 0.0), 0)
    tl.atomic_add(scalarp, tile_sum)


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        pred_c = pred.contiguous()
        target_c = target.contiguous()
        shape = pred_c.shape
        n = pred_c.numel()
        dev = pred_c.device

        reduction = self.reduction
        need_sq = (reduction == "none")

        # one workspace element for the running scalar sum, pre-zeroed by a fill kernel-free op
        scalarp = torch.zeros((1,), dtype=pred_c.dtype, device=dev)
        if need_sq:
            sq = torch.empty(shape, dtype=pred_c.dtype, device=dev)
        else:
            sq = scalarp  # dummy pointer target, never written when NEED_STORE_SQ False

        mask = torch.empty(shape, dtype=torch.bool, device=dev)

        BLOCK_SIZE = 1024
        nprog = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        _mse_fused_kernel[(nprog,)](
            pred_c, target_c, sq, mask, scalarp,
            n, NEED_STORE_SQ=need_sq, BLOCK_SIZE=BLOCK_SIZE,
        )

        if need_sq:
            loss = sq
        elif reduction == "mean":
            loss = (scalarp / n).view(())
        else:  # sum
            loss = scalarp.view(())

        return loss, mask


def get_inputs():
    batch_size = 128
    pred_shape = (batch_size, 3, 32, 32)
    target_shape = (batch_size, 3, 32, 32)
    return [torch.randn(*pred_shape), torch.randn(*target_shape)]


def get_init_inputs():
    return ["none"]
