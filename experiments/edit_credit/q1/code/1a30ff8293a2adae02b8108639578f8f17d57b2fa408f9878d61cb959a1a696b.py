import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_gridstride_reduce_kernel(
    Xp, Zp, Partial,
    n_elements, nprogs,
    ITERS_PER_PROG,
    BLOCK_SIZE: tl.constexpr,
):
    """Grid-stride reduction of elementwise BCEWithLogitsLoss terms over a flat 1D view.

    term_i = max(x,0) - z*x + log(1 + exp(-|x|))   (numerically stable BCE logits form)
    Each program reduces its strided chunk of tiles into Partial[pid].
    """
    pid = tl.program_id(0)
    lane_off = tl.arange(0, BLOCK_SIZE)

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    base_global_block = pid
    stride_blocks = nprogs
    for _ in tl.range(ITERS_PER_PROG):
        gblk = base_global_block + _ * stride_blocks
        offs = gblk * BLOCK_SIZE + lane_off
        mask = offs < n_elements
        x = tl.load(Xp + offs, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(Zp + offs, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        log_term = tl.log(1.0 + tl.exp(-ax))
        pos = tl.maximum(x, 0.0)
        term = pos - z * x + log_term
        term = tl.where(mask, term, 0.0)
        acc += term
    s = tl.sum(acc, 0)
    tl.store(Partial + pid, s)


@triton.jit
def _finalize_kernel(Partial, OutBool, count_f, nprogs, NP_DIV: tl.constexpr):
    """loss = (sum over partials) / count ; out_bool = logical_not(loss) == (loss == 0)."""
    offs = tl.arange(0, NP_DIV)
    pmask = offs < nprogs
    vals = tl.load(Partial + offs, mask=pmask, other=0.0)
    total = tl.sum(vals, 0)
    loss = total / count_f
    res = (loss == 0.0)
    tl.store(OutBool, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        xd = logits.detach().to(torch.float32).contiguous()
        zd = targets.detach().to(torch.float32).contiguous()
        dev = xd.device
        n_elements = xd.numel()

        BLOCK_SIZE = 256
        n_tiles = triton.cdiv(n_elements, BLOCK_SIZE)

        nprogs = 1
        while (nprogs < n_tiles) and (nprogs < 256):
            nprogs *= 2
        if nprogs > n_tiles:
            nprogs = max(1, n_tiles)

        iters = triton.cdiv(n_tiles, nprogs)

        partial_np2 = triton.next_power_of_2(max(1, nprogs))
        partial = torch.zeros((partial_np2,), dtype=torch.float32, device=dev)
        count_f = torch.tensor([float(n_elements)], dtype=torch.float32, device=dev)
        out_bool = torch.empty((1,), dtype=torch.bool, device=dev)

        _bce_gridstride_reduce_kernel[(nprogs,)](
            xd, zd, partial,
            n_elements, nprogs,
            iters,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        _finalize_kernel[(1,)](
            partial, out_bool, count_f, nprogs,
            NP_DIV=partial_np2,
        )

        return out_bool.reshape(())


def get_inputs():
    logits_tensor = torch.randn(64, 10)
    targets_tensor = torch.randn(64, 10)
    return [logits_tensor, targets_tensor]


def get_init_inputs():
    return []
