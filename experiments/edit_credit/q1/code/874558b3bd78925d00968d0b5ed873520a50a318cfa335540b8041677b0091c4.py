import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_argmax_kernel(logits_ptr, targets_ptr, loss_ptr, pred_ptr,
                        batch_size, num_classes, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_C)
    mask = cols < num_classes
    logits = tl.load(logits_ptr + row * num_classes + cols, mask=mask, other=float('-inf'))
    targets = tl.load(targets_ptr + row * num_classes + cols, mask=mask, other=0.0)
    # BCEWithLogitsLoss: max(x,0) - x*z + log(1+exp(-|x|))
    x = logits
    z = targets
    bce = tl.maximum(x, 0.0) - x * z + tl.log(1.0 + tl.exp(-tl.abs(x)))
    bce = tl.where(mask, bce, 0.0)
    row_sum = tl.sum(bce)
    # accumulate into scalar loss via atomic add
    tl.atomic_add(loss_ptr, row_sum)
    # argmax over softmax(logits) == argmax over logits
    pred = tl.argmax(logits, axis=0)
    tl.store(pred_ptr + row, pred)


@triton.jit
def _finalize_loss_kernel(loss_ptr, batch_size, num_classes):
    total = tl.load(loss_ptr)
    tl.store(loss_ptr, total / (batch_size * num_classes))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        batch_size, num_classes = logits.shape
        loss = torch.zeros(1, dtype=logits.dtype, device=logits.device)
        prediction = torch.empty(batch_size, dtype=torch.int64, device=logits.device)
        BLOCK_C = triton.next_power_of_2(num_classes)
        _bce_argmax_kernel[(batch_size,)](
            logits, targets, loss, prediction,
            batch_size, num_classes, BLOCK_C=BLOCK_C,
        )
        _finalize_loss_kernel[(1,)](loss, batch_size, num_classes)
        return loss[0], prediction
