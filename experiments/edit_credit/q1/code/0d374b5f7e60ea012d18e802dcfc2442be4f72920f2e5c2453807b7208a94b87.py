import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, batch, height, width, c, h_block, w_block):
    # x: [batch, channels, height, width]
    # out: [batch, height, width, channels]
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c-1) mod C, h, w]
    b = tl.program_id(0)
    hb = tl.program_id(1)
    wb = tl.program_id(2)
    c = tl.program_id(3)

    h0 = hb * h_block
    w0 = wb * w_block
    h_off = tl.arange(0, h_block)
    w_off = tl.arange(0, w_block)
    h_mask = (h0 + h_off) < height
    w_mask = (w0 + w_off) < width
    mask = h_mask[:, None] & w_mask[None, :]

    # input index for x[b, c, h, w]
    in_idx = ((c * height + (h0 + h_off)) * width + (w0 + w_off))
    val = tl.load(x_ptr + b * (3 * height * width) + in_idx, mask=mask, other=0)

    prev_c = (c - 1) % 3
    prev_idx = ((prev_c * height + (h0 + h_off)) * width + (w0 + w_off))
    prev_val = tl.load(x_ptr + b * (3 * height * width) + prev_idx, mask=mask, other=0)

    result = val ^ prev_val

    # output index for out[b, h, w, c]
    out_idx = ((h0 + h_off) * width + (w0 + w_off)) * 3 + c
    tl.store(out_ptr + b * (height * width * 3) + out_idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        out = torch.empty((batch, height, width, channels), dtype=x.dtype, device=x.device)
        h_block = 32
        w_block = 32
        grid = (batch, (height + h_block - 1) // h_block, (width + w_block - 1) // w_block, channels)
        _permute_xor_kernel[grid](
            x, out, batch, height, width, channels, h_block, w_block,
        )
        return out
