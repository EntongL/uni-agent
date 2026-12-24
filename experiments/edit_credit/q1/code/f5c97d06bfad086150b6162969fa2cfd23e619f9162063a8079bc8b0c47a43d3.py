import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_partial_kernel(logits_ptr, targets_ptr, partial_sums_ptr,
                        total_elements,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    x = tl.load(logits_ptr + offsets, mask=mask, other=0.0)
    z = tl.load(targets_ptr + offsets, mask=mask, other=0.0)

    # BCEWithLogitsLoss elementwise: max(x,0) - x*z + log(1 + exp(-|x|))
    abs_x = tl.abs(x)
    loss_elem = tl.maximum(x, 0.0) - x * z + tl.log(tl.exp(-abs_x) + 1.0)
    loss_elem = tl.where(mask, loss_elem, 0.0)

    block_sum = tl.sum(loss_elem)
    tl.store(partial_sums_ptr + pid, block_sum)


@triton.jit
def _bce_reduce_kernel(partial_sums_ptr, loss_ptr, num_blocks, total_elements,
                       BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_blocks
    partials = tl.load(partial_sums_ptr + offsets, mask=mask, other=0.0)
    total_sum = tl.sum(partials)
    loss_mean = total_sum / total_elements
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
        device = logits.device

        # BCEWithLogitsLoss with two-kernel reduction
        BLOCK_SIZE_BCE = 128
        num_blocks = triton.cdiv(total_elements, BLOCK_SIZE_BCE)
        partial_sums = torch.empty(num_blocks, device=device, dtype=logits.dtype)
        _bce_partial_kernel[(num_blocks,)](
            logits, targets, partial_sums,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE_BCE,
        )
        loss_scalar = torch.empty((), device=device, dtype=logits.dtype)
        BLOCK_REDUCE = triton.next_power_of_2(num_blocks)
        _bce_reduce_kernel[(1,)](
            partial_sums, loss_scalar, num_blocks, total_elements,
            BLOCK_SIZE=BLOCK_REDUCE,
        )
        loss = loss_scalar

        # GLU: input_glu is (batch_size, 2*num_features), output is (batch_size, num_features)
        glu_output = torch.empty((batch_size, num_features), device=device, dtype=input_glu.dtype)
        BLOCK_M = triton.next_power_of_2(batch_size)
        BLOCK_N = triton.next_power_of_2(num_features)
        grid_glu = (triton.cdiv(batch_size, BLOCK_M), triton.cdiv(num_features, BLOCK_N))
        _glu_kernel[grid_glu](
            input_glu, glu_output,
            num_features, batch_size,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )

        return loss, glu_output
