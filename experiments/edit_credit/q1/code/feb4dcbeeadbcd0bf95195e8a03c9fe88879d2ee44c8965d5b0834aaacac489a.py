import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_and_reduce_kernel(logits_ptr, targets_ptr, scalar_loss_ptr,
                           total_elements,
                           BLOCK_SIZE: tl.constexpr):
    # Single-program kernel: compute BCE with logits and reduce to mean
    _acc = tl.zeros((BLOCK_SIZE,), dtype=logits_ptr.dtype.element_ty)
    total = tl.zeros((), dtype=logits_ptr.dtype.element_ty)
    for start in range(0, total_elements, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < total_elements
        x = tl.load(logits_ptr + offsets, mask=mask, other=0.0)
        z = tl.load(targets_ptr + offsets, mask=mask, other=0.0)
        # BCE with logits: max(x,0) - x*z + log(1 + exp(-|x|))
        abs_x = tl.abs(x)
        loss_elem = tl.maximum(x, 0.0) - x * z + tl.log(tl.exp(-abs_x) + 1.0)
        total += tl.sum(tl.where(mask, loss_elem, 0.0))
    mean_loss = total / total_elements
    tl.store(scalar_loss_ptr, mean_loss)


@triton.jit
def _glu_kernel(input_ptr, output_ptr,
                num_features, total_pairs,
                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_pairs

    batch_idx = offsets // num_features
    feat_idx = offsets % num_features

    x_offset = batch_idx * (2 * num_features) + feat_idx
    gate_offset = batch_idx * (2 * num_features) + num_features + feat_idx

    x = tl.load(input_ptr + x_offset, mask=mask)
    gate = tl.load(input_ptr + gate_offset, mask=mask)

    sigmoid_gate = 1.0 / (1.0 + tl.exp(-gate))
    result = x * sigmoid_gate

    tl.store(output_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        batch_size = logits.shape[0]
        num_features = self.num_features

        # BCE With Logits Loss (mean reduction)
        total_elements = logits.numel()
        logits_flat = logits.contiguous().view(-1)
        targets_flat = targets.contiguous().view(-1)

        scalar_loss = torch.empty((), device=logits.device, dtype=logits.dtype)
        BLOCK_SIZE_BCE = 256
        _bce_and_reduce_kernel[(1,)](
            logits_flat, targets_flat, scalar_loss,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE_BCE,
        )

        loss = scalar_loss

        # GLU
        total_pairs = batch_size * num_features
        input_flat = input_glu.contiguous().view(-1)
        glu_output = torch.empty(batch_size, num_features, device=input_glu.device, dtype=input_glu.dtype)
        glu_flat = glu_output.view(-1)

        BLOCK_SIZE_GLU = 256
        grid_glu = (triton.cdiv(total_pairs, BLOCK_SIZE_GLU),)
        _glu_kernel[grid_glu](
            input_flat, glu_flat,
            num_features, total_pairs,
            BLOCK_SIZE=BLOCK_SIZE_GLU,
        )

        return loss, glu_output
