import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, height, width, shift_h, shift_w,
                  BLOCK: tl.constexpr):
    # x and out are (batch, height, width), contiguous.
    # roll along dims (0, 1) with shifts (shift_h, shift_w).
    # For output element (b, h, w), source is:
    #   b_src = (b - shift_h) mod batch   -> but batch handled externally
    #   h_src = (h - shift_h) mod height
    #   w_src = (w - shift_w) mod width
    # We iterate over flattened (h, w) for a given batch index.
    # Actually, roll on dim 0 means batch dimension too.
    # Let's handle the full 3D tensor.
    # Each program handles a tile of the output tensor.
    pid = tl.program_id(0)
    # Total elements along (height, width) for one batch slice
    hw = height * width
    # We process one batch slice per program, tiled along hw
    # Number of batch slices = batch_size, but we don't pass it.
    # Instead, flatten the entire tensor and compute indices.
    # Total size = batch * height * width
    # Let's just do a 1D flatten approach.
    # total_elements = batch * height * width
    # For output index i (flattened), compute (b, h, w), then source (b_src, h_src, w_src)
    # b = i // (height * width)
    # hw_idx = i % (height * width)
    # h = hw_idx // width
    # w = hw_idx % width
    # b_src = (b - shift_b) mod batch  -- but shift is only for dims (0,1)
    # Actually shifts=(1,-2) for dims=(0,1), so:
    #   dim 0 (batch): shift by 1
    #   dim 1 (height): shift by -2
    #   dim 2 (width): no shift
    # So: b_src = (b - 1) mod batch, h_src = (h - (-2)) mod height = (h + 2) mod height, w_src = w

    # Since we don't know batch size directly, pass it as a parameter.
    # Let me restructure: pass batch_size too.
    pass


@triton.jit
def _roll_kernel_v2(x_ptr, out_ptr, batch, height, width,
                     shift_b, shift_h, shift_w,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    hw = height * width
    # Each program handles BLOCK elements from the flattened tensor
    # Total elements = batch * height * width
    total = batch * hw
    # Use a grid that covers the whole tensor
    offset = pid * BLOCK
    mask = offset + tl.arange(0, BLOCK) < total
    idx = offset + tl.arange(0, BLOCK)

    # Compute output coordinates
    b = idx // hw
    hw_idx = idx % hw
    h = hw_idx // width
    w = hw_idx % width

    # Compute source coordinates (roll semantics)
    # torch.roll(x, shifts=s, dims=d): output[i] = input[(i - s) mod size]
    # So for output at position i, source is at (i - s) mod size
    b_src = (b - shift_b) % batch
    h_src = (h - shift_h) % height
    w_src = (w - shift_w) % width

    # Source flat index
    src_idx = (b_src * height + h_src) * width + w_src

    val = tl.load(x_ptr + src_idx, mask=mask, other=0)
    tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, height, width = x.shape
        shift_b, shift_h = self.shift[0], self.shift[1]
        shift_w = 0
        BLOCK = 4096
        total = batch * height * width
        grid = (triton.cdiv(total, BLOCK),)
        _roll_kernel_v2[grid](
            x, out, batch, height, width,
            shift_b, shift_h, shift_w,
            BLOCK=BLOCK,
        )
        return out
