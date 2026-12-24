import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel_bce_glu(logits_ptr, targets_ptr, glu_in_ptr, glu_out_ptr, loss_ptr,
                    BS, NF,
                    BLOCK_INNER: tl.constexpr):
    # Grid: (BS,)  -- one program per row
    # Each program:
    #   1) computes BCE for its single logit/target element, atomically adds to loss accumulator
    #   2) computes GLU for its row: NF output elements from 2*NF input elements
    row = tl.program_id(0)

    # --- BCE for this row (single element since logits is (BS, 1)) ---
    x_val = tl.load(logits_ptr + row)
    z_val = tl.load(targets_ptr + row)
    ax = tl.abs(x_val)
    bce_val = tl.maximum(x_val, 0.0) - x_val * z_val + tl.log(tl.exp(-ax) + 1.0)
    tl.atomic_add(loss_ptr, bce_val)

    # --- GLU for this row ---
    # glu_in row pointer: glu_in + row * (2*NF)
    # output row pointer: glu_out + row * NF
    # Loop over NF elements in tiles of BLOCK_INNER
    col_offs = tl.arange(0, BLOCK_INNER)
    col_mask = col_offs < NF

    x1 = tl.load(glu_in_ptr + row * (2 * NF) + col_offs, mask=col_mask, other=0.0)
    x2 = tl.load(glu_in_ptr + row * (2 * NF) + NF + col_offs, mask=col_mask, other=0.0)
    result = x1 * tl.sigmoid(x2)
    tl.store(glu_out_ptr + row * NF + col_offs, result, mask=col_mask)


@triton.jit
def _kernel_div_loss(loss_ptr, BS):
    # Divide accumulated sum by BS to get mean
    s = tl.load(loss_ptr)
    tl.store(loss_ptr, s / BS)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        BS = logits.shape[0]
        NF = self.num_features
        dev = logits.device
        dt = logits.dtype

        # loss accumulator (will hold sum, then divided by BS)
        loss_acc = torch.zeros((), device=dev, dtype=dt)
        glu_out = torch.empty((BS, NF), device=dev, dtype=input_glu.dtype)

        BLOCK_INNER = triton.next_power_of_2(NF)

        _kernel_bce_glu[(BS,)](
            logits, targets, input_glu, glu_out, loss_acc,
            BS, NF,
            BLOCK_INNER=BLOCK_INNER,
        )

        # Normalize: sum -> mean
        _kernel_div_loss[(1,)](loss_acc, BS)

        return loss_acc, glu_out
