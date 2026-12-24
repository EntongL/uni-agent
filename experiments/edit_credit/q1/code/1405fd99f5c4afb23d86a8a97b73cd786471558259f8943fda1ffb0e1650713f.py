import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ge_kernel(
    x_ptr, out_ptr,
    total_elements,
    H, W,
    pad_top, pad_bottom, pad_left, pad_right,
    constant,
    BLOCK: tl.constexpr,
):
    # each program handles a contiguous chunk of the output tensor
    # output shape: (B*C, out_h, out_w) flattened
    out_h = H + pad_top + pad_bottom
    out_w = W + pad_left + pad_right
    total_out = total_elements * out_h * out_w

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    stride = total_out // num_progs
    start = pid * stride
    end = start + stride + BLOCK

    for i in range(start, end, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        # compute output row/col from flat index
        flat_idx = idx
        # output is (B*C, out_h, out_w)
        bc = flat_idx // (out_h * out_w)
        rem = flat_idx % (out_h * out_w)
        oh = rem // out_w
        ow = rem % out_w
        src_row = oh - pad_top
        src_col = ow - pad_left
        valid = (src_row >= 0) & (src_row < H) & (src_col >= 0) & (src_col < W)
        src_idx = bc * H * W + src_row * W + src_col
        vals = tl.load(x_ptr + src_idx, mask=valid, other=constant)
        result = (vals >= 0.0).to(out_ptr.dtype.element_type)
        tl.store(out_ptr + idx, result, mask=idx < total_out)


class ModelNew(nn.Module):
    def __init__(self, pad_value, constant):
        super().__init__()
        self.pad_top, self.pad_bottom, self.pad_left, self.pad_right = pad_value
        self.constant = constant

    def forward(self, x):
        B, C, H, W = x.shape
        out_h = H + self.pad_top + self.pad_bottom
        out_w = W + self.pad_left + self.pad_right
        out = torch.empty((B, C, out_h, out_w), dtype=torch.bool, device=x.device)
        total_elements = B * C
        BLOCK = 4096
        _pad_ge_kernel[(256,)](
            x, out, total_elements, H, W,
            self.pad_top, self.pad_bottom, self.pad_left, self.pad_right,
            self.constant,
            BLOCK=BLOCK,
        )
        return out
