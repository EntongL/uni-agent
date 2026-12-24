import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_bce_glu_single_kernel(logits_ptr, targets_ptr, input_glu_ptr,
                                 loss_ptr, glu_out_ptr,
                                 num_features, batch_size,
                                 BLOCK_B: tl.constexpr, BLOCK_NF: tl.constexpr):
    # Single kernel: compute BCE mean loss and GLU output
    # Grid: (1,) — one program does everything since sizes are small

    # --- BCE With Logits Loss (mean reduction) ---
    # logits and targets are (batch_size, 1), so batch_size elements total
    b_offsets = tl.arange(0, BLOCK_B)
    b_mask = b_offsets < batch_size

    x = tl.load(logits_ptr + b_offsets, mask=b_mask, other=0.0)
    z = tl.load(targets_ptr + b_offsets, mask=b_mask, other=0.0)

    abs_x = tl.abs(x)
    bce_vals = tl.maximum(x, 0.0) - x * z + tl.log(tl.exp(-abs_x) + 1.0)
    bce_vals = tl.where(b_mask, bce_vals, 0.0)
    loss_mean = tl.sum(bce_vals) / batch_size
    tl.store(loss_ptr, loss_mean)

    # --- GLU: input_glu (batch_size, 2*num_features) -> output (batch_size, num_features) ---
    # Process all batch elements and features in tiles
    f_offsets = tl.arange(0, BLOCK_NF)
    f_mask = f_offsets < num_features

    # 2D tile: (BLOCK_B, BLOCK_NF)
    b_2d = b_offsets[:, None]  # (BLOCK_B, 1)
    f_2d = f_offsets[None, :]  # (1, BLOCK_NF)
    mask_2d = (b_2d < batch_size) & (f_2d < num_features)  # (BLOCK_B, BLOCK_NF)

    # x_part = input_glu[b, f], y_part = input_glu[b, num_features + f]
    in_offsets = b_2d * (2 * num_features) + f_2d
    x_glu = tl.load(input_glu_ptr + in_offsets, mask=mask_2d, other=0.0)
    y_glu = tl.load(input_glu_ptr + in_offsets + num_features, mask=mask_2d, other=0.0)

    glu_result = x_glu * tl.sigmoid(y_glu)

    out_offsets = b_2d * num_features + f_2d
    tl.store(glu_out_ptr + out_offsets, glu_result, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        batch_size = logits.shape[0]
        num_features = self.num_features
        device = logits.device
        dtype = logits.dtype

        loss_scalar = torch.empty((), device=device, dtype=dtype)
        glu_output = torch.empty((batch_size, num_features), device=device, dtype=input_glu.dtype)

        BLOCK_B = triton.next_power_of_2(batch_size)
        BLOCK_NF = triton.next_power_of_2(num_features)

        _fused_bce_glu_single_kernel[(1,)](
            logits, targets, input_glu,
            loss_scalar, glu_output,
            num_features, batch_size,
            BLOCK_B=BLOCK_B, BLOCK_NF=BLOCK_NF,
        )

        return loss_scalar, glu_output
