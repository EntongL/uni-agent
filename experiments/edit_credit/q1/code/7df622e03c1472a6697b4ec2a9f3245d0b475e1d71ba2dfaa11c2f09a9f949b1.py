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
    loss_elem = tl.maximum(x, 0.0) - x * z + tl.log(tl.exp(-abs_x) + 1.0)

    # Sum all elements then divide by total to get mean
    total_loss = tl.sum(tl.where(mask, loss_elem, 0.0))
    mean_loss = total_loss / total_elements

    # Only first program writes the scalar loss
    if pid == 0:
        tl.store(loss_ptr, mean_loss)


@triton.jit
def _glu_kernel(input_ptr, output_ptr,
                num_features, total_pairs,
                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_pairs

    # input_glu shape: (batch_size, num_features * 2)
    # For each pair index (batch_idx, feature_idx):
    #   x1 = input[batch_idx, feature_idx]
    #   x2 = input[batch_idx, num_features + feature_idx]
    #   out = x1 * sigmoid(x2)
    # Linear index: idx = batch_idx * (2*num_features) + feature_idx for x1
    #               idx = batch_idx * (2*num_features) + num_features + feature_idx for x2
    # We flatten: total_pairs = batch_size * num_features
    # batch_idx = offset // num_features, feature_idx = offset % num_features
    batch_idx = offsets // num_features
    feature_idx = offsets % num_features
    row_stride = 2 * num_features

    x1_offset = batch_idx * row_stride + feature_idx
    x2_offset = batch_idx * row_stride + num_features + feature_idx

    x1 = tl.load(input_ptr + x1_offset, mask=mask)
    x2 = tl.load(input_ptr + x2_offset, mask=mask)

    sigmoid_x2 = tl.sigmoid(x2)
    result = x1 * sigmoid_x2

    out_offset = batch_idx * num_features + feature_idx
    tl.store(output_ptr + out_offset, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        batch_size = logits.shape[0]
        num_features = self.num_features

        # BCEWithLogitsLoss
        total_elements = logits.numel()
        loss_scalar = torch.empty((), device=logits.device, dtype=logits.dtype)
        BLOCK_SIZE_BCE = 128
        grid_bce = (triton.cdiv(total_elements, BLOCK_SIZE_BCE),)
        _bce_with_logits_kernel[grid_bce](
            logits, targets, loss_scalar,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE_BCE,
        )
        loss = loss_scalar

        # GLU
        glu_output = torch.empty((batch_size, num_features), device=input_glu.device, dtype=input_glu.dtype)
        total_pairs = batch_size * num_features
        BLOCK_SIZE_GLU = 128
        grid_glu = (triton.cdiv(total_pairs, BLOCK_SIZE_GLU),)
        _glu_kernel[grid_glu](
            input_glu, glu_output,
            num_features, total_pairs,
            BLOCK_SIZE=BLOCK_SIZE_GLU,
        )

        return loss, glu_output
