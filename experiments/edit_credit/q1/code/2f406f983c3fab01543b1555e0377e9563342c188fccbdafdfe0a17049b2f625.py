import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_with_logits_kernel(logits_ptr, targets_ptr, loss_ptr,
                            total_elements,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    x = tl.load(logits_ptr + offsets, mask=mask)
    z = tl.load(targets_ptr + offsets, mask=mask)

    # BCE with logits: max(x,0) - x*z + log(1 + exp(-abs(x)))
    abs_x = tl.abs(x)
    loss_elements = tl.maximum(x, 0.0) - x * z + tl.log(tl.exp(-abs_x) + 1.0)

    # Sum all elements then divide by total
    loss_sum = tl.sum(tl.where(mask, loss_elements, 0.0))
    loss_val = loss_sum / total_elements

    if pid == 0:
        tl.store(loss_ptr, loss_val)


@triton.jit
def _glu_kernel(input_ptr, output_ptr,
                num_features, total_pairs,
                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_pairs

    # input_glu shape: (batch_size, num_features * 2)
    # For each element index i in [0, batch_size * num_features):
    #   batch_idx = i // num_features
    #   feat_idx = i % num_features
    #   x1 = input[batch_idx * 2*num_features + feat_idx]
    #   x2 = input[batch_idx * 2*num_features + num_features + feat_idx]
    #   output[i] = x1 * sigmoid(x2)

    batch_idx = offsets // num_features
    feat_idx = offsets % num_features

    x1_offset = batch_idx * (2 * num_features) + feat_idx
    x2_offset = batch_idx * (2 * num_features) + num_features + feat_idx

    x1 = tl.load(input_ptr + x1_offset, mask=mask)
    x2 = tl.load(input_ptr + x2_offset, mask=mask)

    sigmoid_x2 = tl.sigmoid(x2)
    result = x1 * sigmoid_x2

    tl.store(output_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        batch_size = logits.shape[0]
        num_features = self.num_features

        # BCEWithLogitsLoss
        total_elements = logits.numel()
        loss = torch.empty((), device=logits.device, dtype=logits.dtype)
        BLOCK_SIZE_BCE = 256
        grid_bce = (triton.cdiv(total_elements, BLOCK_SIZE_BCE),)
        _bce_with_logits_kernel[grid_bce](
            logits, targets, loss,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE_BCE,
        )

        # GLU
        total_pairs = batch_size * num_features
        glu_output = torch.empty((batch_size, num_features), device=input_glu.device, dtype=input_glu.dtype)
        BLOCK_SIZE_GLU = 256
        grid_glu = (triton.cdiv(total_pairs, BLOCK_SIZE_GLU),)
        _glu_kernel[grid_glu](
            input_glu, glu_output,
            num_features, total_pairs,
            BLOCK_SIZE=BLOCK_SIZE_GLU,
        )

        return loss, glu_output
