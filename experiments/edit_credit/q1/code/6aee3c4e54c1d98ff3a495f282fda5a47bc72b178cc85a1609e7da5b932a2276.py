import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_clip_scalar_kernel(logits_ptr, targets_ptr, out_ptr, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    # Single fused kernel: per-program BCE partial sum + grid-wide atomic
    # accumulation of (sum, count). Program 0 performs the final mean and the
    # clip-to-[0,1], storing a 0-dim scalar to out_ptr.
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    logits = tl.load(logits_ptr + offsets, mask=mask)
    targets = tl.load(targets_ptr + offsets, mask=mask)

    # stable BCE-with-logits: max(x,0) - x*z + log(1 + exp(-|x|))
    abs_x = tl.abs(logits)
    bce = tl.maximum(logits, 0.0) - logits * targets + tl.log(1.0 + tl.exp(-abs_x))

    sum_part = tl.sum(tl.where(mask, bce, 0.0))
    cnt_part = tl.sum(tl.where(mask, 1.0, 0.0))

    sum_slot = out_ptr
    cnt_slot = out_ptr + 1
    done_slot = out_ptr + 2
    res_slot = out_ptr + 3

    tl.atomic_add(sum_slot, sum_part)
    tl.atomic_add(cnt_slot, cnt_part)
    tl.atomic_add(done_slot, 1.0)

    # Program 0 spins until every program has contributed its partial, then
    # writes the clipped mean to res_slot.
    if pid == 0:
        done = 0.0
        while done < tl.cast(tl.num_programs(0), tl.float32):
            done = tl.load(done_slot, volatile=True)
        total = tl.load(sum_slot, volatile=True)
        count = tl.load(cnt_slot, volatile=True)
        mean = total / count
        mean = tl.maximum(mean, 0.0)
        mean = tl.minimum(mean, 1.0)
        tl.store(res_slot, mean)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        n_elements = logits.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        # slots: [sum, count, done, result]
        scratch = torch.empty(4, device=logits.device, dtype=logits.dtype)
        scratch[0] = 0.0
        scratch[1] = 0.0
        scratch[2] = 0.0
        scratch[3] = 0.0
        _bce_clip_scalar_kernel[grid](logits, targets, scratch, n_elements,
                                      BLOCK_SIZE=BLOCK)
        scalar = torch.tensor(scratch[3].item(), device=logits.device,
                              dtype=logits.dtype)
        return scalar


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
