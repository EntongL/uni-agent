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

    # BCEWithLogitsLoss: max(x,0) - x*z + log(1 + exp(-|x|))
    abs_x = tl.abs(x)
    loss_elem = tl.maximum(x, 0.0) - x * z + tl.log(tl.exp(-abs_x) + 1.0)

    # Sum then divide by total_elements for mean reduction
    loss_sum = tl.sum(tl.where(mask, loss_elem, 0.0))
    loss_mean = loss_sum / total_elements

    # Only first program writes the scalar loss
    if pid == 0:
        tl.store(loss_ptr, loss_mean)


@triton.jit
def _glu_kernel(input_ptr, output_ptr,
                num_features, total_rows,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    row_start = pid_m * BLOCK_M
    col_start = pid_n * BLOCK_N

    row_offsets = row_start + tl.arange(0, BLOCK_M)
    col_offsets = col_start + tl.arange(0, BLOCK_N)

    row_mask = row_offsets < total_rows
    col_mask = col_offsets < num_features

    mask2d = row_mask[:, None] & col_mask[None, :]

    # Load first half: input[row, col]
    x1 = tl.load(input_ptr + row_offsets[:, None] * (2 * num_features) + col_offsets[None, :],
                 mask=mask2d, other=0.0)
    # Load second half: input[row, col + num_features]
    x2 = tl.load(input_ptr + row_offsets[:, None] * (2 * num_features) + (col_offsets[None, :] + num_features),
                 mask=mask2d, other=0.0)

    # GLU: x1 * sigmoid(x2)
    result = x1 * tl.sigmoid(x2)

    tl.store(output_ptr + row_offsets[:, None] * num_features + col_offsets[None, :],
             result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        batch_size = logits.shape[0]
        total_elements = logits.numel()
        num_features = self.num_features

        # BCEWithLogitsLoss
        loss_scalar = torch.empty((), device=logits.device, dtype=logits.dtype)
        BLOCK_SIZE_BCE = triton.next_power_of_2(total_elements)
        _bce_with_logits_kernel[(1,)](
            logits, targets, loss_scalar,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE_BCE,
        )
        loss = loss_scalar

        # GLU
        glu_output = torch.empty((batch_size, num_features), device=input_glu.device, dtype=input_glu.dtype)
        BLOCK_M = min(triton.next_power_of_2(batch_size), 128)
        BLOCK_N = min(triton.next_power_of_2(num_features), 128)
        grid_glu = (triton.cdiv(batch_size, BLOCK_M), triton.cdiv(num_features, BLOCK_N))
        _glu_kernel[grid_glu](
            input_glu, glu_output,
            num_features, batch_size,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )

        return loss, glu_output
