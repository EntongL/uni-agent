import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_bce_glu_kernel(logits_ptr, targets_ptr, input_glu_ptr,
                          bce_elem_ptr, glu_out_ptr,
                          num_features, total_logit_elems,
                          BLOCK_NF: tl.constexpr):
    # Each program handles one batch element
    pid = tl.program_id(0)

    # --- BCE part: logits and targets are (batch, 1) so one element per row ---
    x = tl.load(logits_ptr + pid)
    z = tl.load(targets_ptr + pid)
    abs_x = tl.abs(x)
    bce_val = tl.maximum(x, 0.0) - x * z + tl.log(tl.exp(-abs_x) + 1.0)
    tl.store(bce_elem_ptr + pid, bce_val)

    # --- GLU part: input_glu is (batch, 2*num_features) ---
    feat_offsets = tl.arange(0, BLOCK_NF)
    feat_mask = feat_offsets < num_features

    base = input_glu_ptr + pid * (2 * num_features)
    x_glu = tl.load(base + feat_offsets, mask=feat_mask)
    y_glu = tl.load(base + num_features + feat_offsets, mask=feat_mask)

    glu_result = x_glu * tl.sigmoid(y_glu)

    out_base = glu_out_ptr + pid * num_features
    tl.store(out_base + feat_offsets, glu_result, mask=feat_mask)


@triton.jit
def _reduce_mean_kernel(bce_elem_ptr, loss_ptr, count,
                        BLOCK_SIZE: tl.constexpr):
    # Simple reduction: sum all elements then divide by count
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < count
    vals = tl.load(bce_elem_ptr + offsets, mask=mask, other=0.0)
    total = tl.sum(vals)
    mean_val = total / count
    tl.store(loss_ptr, mean_val)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        batch_size = logits.shape[0]
        num_features = self.num_features
        total_logit_elems = logits.numel()
        device = logits.device
        dtype = logits.dtype

        bce_elem = torch.empty((batch_size,), device=device, dtype=dtype)
        glu_output = torch.empty((batch_size, num_features), device=device, dtype=input_glu.dtype)
        loss_scalar = torch.empty((), device=device, dtype=dtype)

        BLOCK_NF = triton.next_power_of_2(num_features)
        grid_fused = (batch_size,)
        _fused_bce_glu_kernel[grid_fused](
            logits, targets, input_glu,
            bce_elem, glu_output,
            num_features, total_logit_elems,
            BLOCK_NF=BLOCK_NF,
        )

        BLOCK_RED = triton.next_power_of_2(batch_size)
        _reduce_mean_kernel[(1,)](
            bce_elem, loss_scalar, batch_size,
            BLOCK_SIZE=BLOCK_RED,
        )

        return loss_scalar, glu_output
