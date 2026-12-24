import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_with_logits_mean_kernel(logits_ptr, targets_ptr, loss_ptr,
                                 n_elements,
                                 BLOCK_SIZE: tl.constexpr):
    # Single kernel: load all logits/targets in tiles, compute BCE elementwise, reduce to mean
    acc = tl.zeros((BLOCK_SIZE,), dtype=logits_ptr.dtype.element_ty)
    total = tl.zeros((), dtype=logits_ptr.dtype.element_ty)
    for start in tl.range(0, n_elements, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(logits_ptr + offsets, mask=mask, other=0.0)
        z = tl.load(targets_ptr + offsets, mask=mask, other=0.0)
        abs_x = tl.abs(x)
        elem = tl.maximum(x, 0.0) - x * z + tl.log(tl.exp(-abs_x) + 1.0)
        elem = tl.where(mask, elem, 0.0)
        total += tl.sum(elem)
    mean_loss = total / n_elements
    tl.store(loss_ptr, mean_loss)


@triton.jit
def _glu_elementwise_kernel(input_glu_ptr, glu_out_ptr,
                            num_features,
                            total_pairs,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_pairs

    b_idx = offsets // num_features
    f_idx = offsets % num_features
    two_nf = 2 * num_features

    x1 = tl.load(input_glu_ptr + b_idx * two_nf + f_idx, mask=mask, other=0.0)
    x2 = tl.load(input_glu_ptr + b_idx * two_nf + num_features + f_idx, mask=mask, other=0.0)

    result = x1 * tl.sigmoid(x2)

    out_off = b_idx * num_features + f_idx
    tl.store(glu_out_ptr + out_off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        batch_size = logits.shape[0]
        num_features = self.num_features
        n_elements = logits.numel()
        total_pairs = batch_size * num_features
        device = logits.device
        dtype = logits.dtype

        # BCEWithLogitsLoss (mean reduction) - single program kernel
        loss_scalar = torch.empty((), device=device, dtype=dtype)
        BLOCK_BCE = 256
        _bce_with_logits_mean_kernel[(1,)](
            logits, targets, loss_scalar,
            n_elements,
            BLOCK_SIZE=BLOCK_BCE,
        )
        loss = loss_scalar

        # GLU elementwise
        glu_output = torch.empty((batch_size, num_features), device=device, dtype=input_glu.dtype)
        BLOCK_GLU = 256
        grid_glu = (triton.cdiv(total_pairs, BLOCK_GLU),)
        _glu_elementwise_kernel[grid_glu](
            input_glu, glu_output,
            num_features, total_pairs,
            BLOCK_SIZE=BLOCK_GLU,
        )

        return loss, glu_output
