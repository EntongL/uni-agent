import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(
    src_ptr, dst_ptr,
    height, width,
    min_val, max_val, pad_value,
    BLOCK: tl.constexpr,
):
    # 1D flat approach over the entire output tensor
    # output shape: [batch, 1, height+2, width+2]
    # src shape: [batch, 1, height, width]
    out_w = width + 2
    out_h = height + 2
    total_out = tl.num_programs(0) * BLOCK

    pid = tl.program_id(0)
    offset = pid * BLOCK
    idx = offset + tl.arange(0, BLOCK)

    # For each output index, determine if it's padding or interior
    # output flat index -> (batch, oh, ow)
    # batch = idx // (out_h * out_w)
    # rem = idx % (out_h * out_w)
    # oh = rem // out_w
    # ow = rem % out_w
    # interior if 1 <= oh <= height and 1 <= ow <= width
    # src index = batch * height * width + (oh-1) * width + (ow-1)

    batch_size = idx // (out_h * out_w)
    rem = idx % (out_h * out_w)
    oh = rem // out_w
    ow = rem % out_w

    is_interior = (oh >= 1) & (oh <= height) & (ow >= 1) & (ow <= width)

    src_idx = batch_size * height * width + (oh - 1) * width + (ow - 1)
    vals = tl.load(src_ptr + src_idx, mask=is_interior, other=0)
    vals = tl.minimum(tl.maximum(vals, min_val), max_val)
    result = tl.where(is_interior, vals, pad_value)
    tl.store(dst_ptr + idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        batch, channel, height, width = x.shape
        out_h, out_w = height + 2, width + 2
        out = torch.empty(batch, channel, out_h, out_w, device=x.device, dtype=x.dtype)
        total_elements = out.numel()
        BLOCK = 4096
        num_blocks = (total_elements + BLOCK - 1) // BLOCK
        _clamp_pad2d_kernel[(num_blocks,)](
            x, out, height, width,
            self.min_val, self.max_val, self.padding_value,
            BLOCK=BLOCK,
        )
        return out
