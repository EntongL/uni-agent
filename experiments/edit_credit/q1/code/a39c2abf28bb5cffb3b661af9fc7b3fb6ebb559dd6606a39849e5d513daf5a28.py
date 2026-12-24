import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_bce_glu_kernel(logits_ptr, targets_ptr, input_glu_ptr,
                          loss_ptr, glu_output_ptr,
                          batch_size, num_features,
                          total_bce, total_glu,
                          BLOCK_BCE: tl.constexpr, BLOCK_GLU: tl.constexpr):
    pid = tl.program_id(0)

    # Part 1: BCE with logits loss (first program does this)
    if pid == 0:
        bce_offsets = tl.arange(0, BLOCK_BCE)
        bce_mask = bce_offsets < total_bce
        x = tl.load(logits_ptr + bce_offsets, mask=bce_mask)
        z = tl.load(targets_ptr + bce_offsets, mask=bce_mask)
        abs_x = tl.abs(x)
        loss_elem = tl.maximum(x, 0.0) - x * z + tl.log(1.0 + tl.exp(-abs_x))
        total_loss = tl.sum(tl.where(bce_mask, loss_elem, 0.0)) / total_bce
        tl.store(loss_ptr, total_loss)

    # Part 2: GLU - each program handles a tile of GLU output
    # GLU output shape: (batch_size, num_features)
    # Total GLU elements: batch_size * num_features
    glu_tile_start = pid * BLOCK_GLU
    glu_offsets = glu_tile_start + tl.arange(0, BLOCK_GLU)
    glu_mask = glu_offsets < total_glu

    # Convert linear index to (row, col) in output
    row = glu_offsets // num_features
    col = glu_offsets % num_features

    # Input shape: (batch_size, 2 * num_features)
    input_offset_1 = row * (2 * num_features) + col
    input_offset_2 = row * (2 * num_features) + num_features + col

    x1 = tl.load(input_glu_ptr + input_offset_1, mask=glu_mask)
    x2 = tl.load(input_glu_ptr + input_offset_2, mask=glu_mask)

    result = x1 * tl.sigmoid(x2)
    tl.store(glu_output_ptr + glu_offsets, result, mask=glu_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        batch_size = logits.shape[0]
        num_features = self.num_features
        total_bce = logits.numel()
        total_glu = batch_size * num_features

        loss_tensor = torch.empty((), device=logits.device, dtype=logits.dtype)
        glu_output = torch.empty((batch_size, num_features), device=input_glu.device, dtype=input_glu.dtype)

        BLOCK_BCE = triton.next_power_of_2(total_bce)
        BLOCK_GLU = 128
        num_glu_tiles = triton.cdiv(total_glu, BLOCK_GLU)
        # Grid must cover both BCE (1 program) and GLU tiles
        # Use max(1, num_glu_tiles) programs; program 0 also does BCE
        grid_size = max(1, num_glu_tiles)

        _fused_bce_glu_kernel[(grid_size,)](
            logits, targets, input_glu,
            loss_tensor, glu_output,
            batch_size, num_features,
            total_bce, total_glu,
            BLOCK_BCE=BLOCK_BCE, BLOCK_GLU=BLOCK_GLU,
        )

        return loss_tensor, glu_output
