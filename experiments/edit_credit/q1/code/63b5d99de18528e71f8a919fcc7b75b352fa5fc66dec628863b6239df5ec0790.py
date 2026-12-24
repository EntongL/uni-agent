import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_with_logits_kernel(logits_ptr, targets_ptr, loss_ptr,
                            total_elements,
                            BLOCK_SIZE: tl.constexpr):
    # Single program handles all elements (small tensor: 128 elements)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    x = tl.load(logits_ptr + offsets, mask=mask)
    z = tl.load(targets_ptr + offsets, mask=mask)

    # BCE with logits: max(x,0) - x*z + log(1 + exp(-|x|))
    abs_x = tl.abs(x)
    loss_elem = tl.maximum(x, 0.0) - x * z + tl.log(1.0 + tl.exp(-abs_x))

    total_loss = tl.sum(tl.where(mask, loss_elem, 0.0)) / total_elements
    tl.store(loss_ptr, total_loss)


@triton.jit
def _glu_kernel(input_ptr, output_ptr,
                num_features, total_elements_glu,
                BLOCK_SIZE: tl.constexpr):
    # 1D kernel over output elements
    # output shape: (batch_size, num_features)
    # input shape: (batch_size, 2 * num_features)
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements_glu

    # Convert linear output index to (row, col)
    row = offsets // num_features
    col = offsets % num_features

    # Input offsets: row * (2*num_features) + col (first half)
    #              row * (2*num_features) + num_features + col (second half)
    input_offset_1 = row * (2 * num_features) + col
    input_offset_2 = row * (2 * num_features) + num_features + col

    x1 = tl.load(input_ptr + input_offset_1, mask=mask)
    x2 = tl.load(input_ptr + input_offset_2, mask=mask)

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

        # BCEWithLogitsLoss
        loss_tensor = torch.empty((), device=logits.device, dtype=logits.dtype)
        BLOCK_SIZE_BCE = triton.next_power_of_2(total_elements)
        _bce_with_logits_kernel[(1,)](
            logits, targets, loss_tensor,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE_BCE,
        )
        loss = loss_tensor

        # GLU
        glu_output = torch.empty((batch_size, num_features), device=input_glu.device, dtype=input_glu.dtype)
        total_glu_elements = batch_size * num_features
        BLOCK_SIZE_GLU = 128
        grid_glu = (triton.cdiv(total_glu_elements, BLOCK_SIZE_GLU),)
        _glu_kernel[grid_glu](
            input_glu, glu_output,
            num_features, total_glu_elements,
            BLOCK_SIZE=BLOCK_SIZE_GLU,
        )

        return loss, glu_output
