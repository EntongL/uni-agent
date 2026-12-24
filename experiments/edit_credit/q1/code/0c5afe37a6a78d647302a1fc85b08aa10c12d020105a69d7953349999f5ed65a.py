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

    # BCE with logits: max(x,0) - x*z + log(1+exp(-|x|))
    abs_x = tl.abs(x)
    loss_elements = tl.maximum(x, 0.0) - x * z + tl.log(tl.exp(-abs_x) + 1.0)

    # Sum reduction then divide by total_elements (mean reduction)
    loss_sum = tl.sum(tl.where(mask, loss_elements, 0.0))
    loss_mean = loss_sum / total_elements

    # Only first program writes the scalar loss
    if pid == 0:
        tl.store(loss_ptr, loss_mean)


@triton.jit
def _glu_kernel(input_ptr, output_ptr,
                num_features, batch_size,
                BLOCK_FEATURES: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_f = tl.program_id(1)

    feat_offsets = pid_f * BLOCK_FEATURES + tl.arange(0, BLOCK_FEATURES)
    feat_mask = feat_offsets < num_features

    # x = input[:, :num_features], y = input[:, num_features:]
    x_ptr = input_ptr + pid_b * (2 * num_features) + feat_offsets
    y_ptr = input_ptr + pid_b * (2 * num_features) + num_features + feat_offsets

    x = tl.load(x_ptr, mask=feat_mask)
    y = tl.load(y_ptr, mask=feat_mask)

    # GLU: x * sigmoid(y)
    result = x * tl.sigmoid(y)

    out_ptr = output_ptr + pid_b * num_features + feat_offsets
    tl.store(out_ptr, result, mask=feat_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        batch_size = logits.shape[0]
        total_elements = logits.numel()

        loss_scalar = torch.empty((), device=logits.device, dtype=logits.dtype)

        BLOCK_SIZE_BCE = 256
        grid_bce = (triton.cdiv(total_elements, BLOCK_SIZE_BCE),)
        _bce_with_logits_kernel[grid_bce](
            logits, targets, loss_scalar,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE_BCE,
        )

        glu_output = torch.empty((batch_size, self.num_features), device=input_glu.device, dtype=input_glu.dtype)
        BLOCK_FEATURES = triton.next_power_of_2(self.num_features)
        grid_glu = (batch_size, triton.cdiv(self.num_features, BLOCK_FEATURES))
        _glu_kernel[grid_glu](
            input_glu, glu_output,
            self.num_features, batch_size,
            BLOCK_FEATURES=BLOCK_FEATURES,
        )

        return loss_scalar, glu_output
