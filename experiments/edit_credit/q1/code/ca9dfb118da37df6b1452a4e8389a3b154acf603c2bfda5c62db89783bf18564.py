import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_mean_kernel(logits_ptr, targets_ptr, loss_ptr,
                     total_elements,
                     BLOCK_SIZE: tl.constexpr):
    # Single program computes mean BCE
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    logits = tl.load(logits_ptr + offsets, mask=mask, other=0.0)
    targets = tl.load(targets_ptr + offsets, mask=mask, other=0.0)

    abs_x = tl.abs(logits)
    log_term = tl.log(1.0 + tl.exp(-abs_x))
    bce = tl.maximum(logits, 0.0) - logits * targets + log_term

    bce_sum = tl.sum(tl.where(mask, bce, 0.0), axis=0)
    mean_loss = bce_sum / total_elements
    tl.store(loss_ptr, mean_loss)


@triton.jit
def _glu_elementwise(input_ptr, output_ptr,
                     num_features, total_output_elements,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_output_elements

    row = offsets // num_features
    col = offsets % num_features
    stride_in = 2 * num_features

    x1 = tl.load(input_ptr + row * stride_in + col, mask=mask, other=0.0)
    x2 = tl.load(input_ptr + row * stride_in + col + num_features, mask=mask, other=0.0)

    result = x1 * tl.sigmoid(x2)
    tl.store(output_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        batch_size = logits.shape[0]
        total_elements = logits.numel()
        num_features = self.num_features

        # BCEWithLogitsLoss - single kernel computes mean
        loss_out = torch.empty((), device=logits.device, dtype=logits.dtype)
        _bce_mean_kernel[(1,)](
            logits, targets, loss_out,
            total_elements,
            BLOCK_SIZE=256
        )
        loss = loss_out

        # GLU elementwise
        total_output = batch_size * num_features
        glu_output = torch.empty((batch_size, num_features), device=input_glu.device, dtype=input_glu.dtype)
        BLOCK_SIZE_GLU = 256
        grid_glu = (triton.cdiv(total_output, BLOCK_SIZE_GLU),)
        _glu_elementwise[grid_glu](
            input_glu, glu_output,
            num_features, total_output,
            BLOCK_SIZE=BLOCK_SIZE_GLU
        )

        return loss, glu_output
