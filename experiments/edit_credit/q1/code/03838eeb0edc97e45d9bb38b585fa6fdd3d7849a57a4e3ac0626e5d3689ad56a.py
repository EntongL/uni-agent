import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(x_ptr, out_ptr,
                         pad_w1, pad_h1, pad_w2, pad_h2,
                         in_h, in_w, radian_scaling,
                         BLOCK: tl.constexpr):
    # output shape: (batch, 1, out_h, out_w)
    out_h = in_h + pad_h1 + pad_h2
    out_w = in_w + pad_w1 + pad_w2
    # total elements in output (batch * 1 * out_h * out_w)
    total = out_h * out_w  # per batch element; batch handled via axis
    # We'll flatten over batch*out_h*out_w
    # Use a 1D indexing approach over the whole output tensor
    # out tensor shape: (batch, 1, out_h, out_w), contiguous
    # total elements = batch * out_h * out_w
    # Each program handles a tile of BLOCK elements
    pid = tl.program_id(0)
    # total output elements
    # x shape: (batch, 1, in_h, in_w)
    # We need to map output index -> input index or zero
    # Output is (batch, 1, out_h, out_w)
    # For output element at linear index i:
    #   batch_idx = i // (out_h * out_w)
    #   rem = i % (out_h * out_w)
    #   h_idx = rem // out_w
    #   w_idx = rem % out_w
    #   in_h_idx = h_idx - pad_h1
    #   in_w_idx = w_idx - pad_w1
    #   if 0 <= in_h_idx < in_h and 0 <= in_w_idx < in_w:
    #       val = x[batch_idx, 0, in_h_idx, in_w_idx]
    #   else:
    #       val = 0
    #   out = deg2rad(val) * radian_scaling

    # total output elements
    # batch is implicit; we'll compute it from x_ptr shape
    # Actually, let's just use the total size approach
    # The output tensor has batch * out_h * out_w elements
    # We need to know batch. Let's pass it as a parameter.
    # For now, let's handle it differently - process per batch element

    # Actually, let's just do a simple approach:
    # The output is (batch, 1, out_h, out_w) = (batch, out_h, out_w) effectively
    # Total elements = batch * out_h * out_w
    # We'll use a 1D grid over all elements

    # Let's compute batch from the total size
    # x has batch * in_h * in_w elements
    # We'll pass batch as a parameter

    # For simplicity, let's just handle the 2D case (batch=1 effectively)
    # and tile over out_h * out_w
    # Actually the input is (64, 1, 128, 256) so batch=64

    # Let's do: each program handles one row of the output (out_w elements)
    # across all batch elements
    # Total rows = batch * out_h
    # But out_w = 256 + 1 + 2 = 259, which is not a power of 2

    # Better approach: flatten everything to 1D
    # total_out = batch * out_h * out_w
    # Each program processes BLOCK consecutive elements

    # We need batch as a parameter
    # Let me restructure: pass batch size


@triton.jit
def _pad_deg2rad_kernel_v2(x_ptr, out_ptr,
                           pad_w1, pad_h1, pad_w2, pad_h2,
                           in_h, in_w, batch, radian_scaling,
                           BLOCK: tl.constexpr):
    out_h = in_h + pad_h1 + pad_h2
    out_w = in_w + pad_w1 + pad_w2
    total_out = batch * out_h * out_w

    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = offset + tl.arange(0, BLOCK) < total_out
    idx = offset + tl.arange(0, BLOCK)

    # Decompose linear index
    # out shape: (batch, 1, out_h, out_w) -> effectively (batch, out_h, out_w)
    bw = out_h * out_w  # elements per batch
    batch_idx = idx // bw
    rem = idx % bw
    h_idx = rem // out_w
    w_idx = rem % out_w

    in_h_idx = h_idx - pad_h1
    in_w_idx = w_idx - pad_w1

    # Bounds check
    valid = (in_h_idx >= 0) & (in_h_idx < in_h) & \
            (in_w_idx >= 0) & (in_w_idx < in_w) & mask

    # Load from input: x shape (batch, 1, in_h, in_w)
    # linear index into x: batch_idx * in_h * in_w + in_h_idx * in_w + in_w_idx
    x_linear = batch_idx * in_h * in_w + in_h_idx * in_w + in_w_idx
    x_val = tl.load(x_ptr + x_linear, mask=valid, other=0.0)

    # deg2rad: x * pi / 180
    result = x_val * 0.017453292519943295 * radian_scaling

    tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        batch, _, in_h, in_w = x.shape
        out_h = in_h + self.pad_height_1 + self.pad_height_2
        out_w = in_w + self.pad_width_1 + self.pad_width_2
        out = torch.empty((batch, 1, out_h, out_w), device=x.device, dtype=x.dtype)

        total_out = batch * out_h * out_w
        BLOCK = 4096
        grid = (triton.cdiv(total_out, BLOCK),)

        _pad_deg2rad_kernel_v2[grid](
            x, out,
            self.pad_width_1, self.pad_height_1,
            self.pad_width_2, self.pad_height_2,
            in_h, in_w, batch, self.radian_scaling,
            BLOCK=BLOCK,
        )
        return out
