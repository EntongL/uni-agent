import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_partial_kernel(pred_ptr, tgt_ptr, partial_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(pred_ptr + offs, mask=mask, other=0.0)
    b = tl.load(tgt_ptr + offs, mask=mask, other=0.0)
    diff = a - b
    sq = diff * diff
    s = tl.sum(sq, axis=0)
    tl.store(partial_ptr + pid, s)


@triton.jit
def _reduce_kernel(padded_ptr, out_ptr, numel, NUM_BLOCKS: tl.constexpr):
    offs = tl.arange(0, NUM_BLOCKS)
    vals = tl.load(padded_ptr + offs)
    s = tl.sum(vals, axis=0)
    loss = s / numel
    out = (loss == 0.0).to(tl.int8)
    tl.store(out_ptr, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        predictions = predictions.contiguous()
        targets = targets.contiguous()
        numel = predictions.numel()

        out = torch.empty((), dtype=torch.int8, device=predictions.device)

        BLOCK_SIZE = 1024
        num_blocks = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
        partial = torch.empty(num_blocks, dtype=predictions.dtype, device=predictions.device)
        _mse_partial_kernel[(num_blocks,)](
            predictions, targets, partial, numel, BLOCK_SIZE=BLOCK_SIZE
        )

        NUM_BLOCKS = 1024
        padded = torch.zeros(NUM_BLOCKS, dtype=predictions.dtype, device=predictions.device)
        padded[:num_blocks] = partial
        _reduce_kernel[(1,)](padded, out, numel, NUM_BLOCKS=NUM_BLOCKS)

        return out
