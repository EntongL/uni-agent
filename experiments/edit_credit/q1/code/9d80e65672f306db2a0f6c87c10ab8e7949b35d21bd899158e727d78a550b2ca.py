import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel_bce_glu_fused(logits_ptr, targets_ptr, glu_in_ptr, glu_out_ptr, loss_ptr,
                          BS, NF,
                          BLOCK_INNER: tl.constexpr):
    # Single kernel launch. Grid: (BS,)
    # Each program:
    #   1) computes BCE/BS for its logit/target, atomically adds to loss (accumulates mean directly)
    #   2) computes GLU for its row
    row = tl.program_id(0)

    # --- BCE contribution to mean (divide by BS here so atomic_add accumulates the mean) ---
    x_val = tl.load(logits_ptr + row)
    z_val = tl.load(targets_ptr + row)
    ax = tl.abs(x_val)
    bce_val = (tl.maximum(x_val, 0.0) - x_val * z_val + tl.log(tl.exp(-ax) + 1.0)) / BS
    tl.atomic_add(loss_ptr, bce_val)

    # --- GLU for this row ---
    col_offs = tl.arange(0, BLOCK_INNER)
    col_mask = col_offs < NF

    x1 = tl.load(glu_in_ptr + row * (2 * NF) + col_offs, mask=col_mask, other=0.0)
    x2 = tl.load(glu_in_ptr + row * (2 * NF) + NF + col_offs, mask=col_mask, other=0.0)
    result = x1 * tl.sigmoid(x2)
    tl.store(glu_out_ptr + row * NF + col_offs, result, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        BS = logits.shape[0]
        NF = self.num_features
        dev = logits.device
        dt = logits.dtype

        loss_acc = torch.zeros((), device=dev, dtype=dt)
        glu_out = torch.empty((BS, NF), device=dev, dtype=input_glu.dtype)

        BLOCK_INNER = triton.next_power_of_2(NF)

        _kernel_bce_glu_fused[(BS,)](
            logits, targets, input_glu, glu_out, loss_acc,
            BS, NF,
            BLOCK_INNER=BLOCK_INNER,
        )

        return loss_acc, glu_out
