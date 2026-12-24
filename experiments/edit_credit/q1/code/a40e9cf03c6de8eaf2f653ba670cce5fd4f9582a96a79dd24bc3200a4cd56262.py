import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, height, width, H_BLOCK: tl.constexpr, W_BLOCK: tl.constexpr):
    # x: [batch, channels, height, width]
    # out: [batch, height, width, channels]
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c-1) mod 3, h, w]
    b = tl.program_id(0)
    hb = tl.program_id(1)
    wb = tl.program_id(2)

    h0 = hb * H_BLOCK
    w0 = wb * W_BLOCK
    h_off = tl.arange(0, H_BLOCK)
    w_off = tl.arange(0, W_BLOCK)
    h_mask = (h0 + h_off) < height
    w_mask = (w0 + w_off) < width
    mask = h_mask[:, None] & w_mask[None, :]

    # input index for x[b, c, h, w] with c in {0,1,2}
    in_base = b * (3 * height * width)
    idx0 = (h0 + h_off) * width + (w0 + w_off)
    v0 = tl.load(x_ptr + in_base + idx0, mask=mask, other=0)
    v1 = tl.load(x_ptr + in_base + height * width + idx0, mask=mask, other=0)
    v2 = tl.load(x_ptr + in_base + 2 * height * width + idx0, mask=mask, other=0)

    out_base = b * (height * width * 3)
    out_idx = (h0 + h_off) * width + (w0 + w_off)
    tl.store(out_ptr + out_base + out_idx * 3 + 0, v0 ^ v2, mask=mask)
    tl.store(out_ptr + out_base + out_idx * 3 + 1, v1 ^ v0, mask=mask)
    tl.store(out_ptr + out_base + out_idx * 3 + 2, v2 ^ v1, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        out = torch.empty((batch, height, width, channels), dtype=x.dtype, device=x.device)
        h_block = 32
        w_block = 32
        grid = (batch, (height + h_block - 1) // h_block, (width + w_block - 1) // w_block)
        _permute_xor_kernel[grid](
            x, out, height, width, H_BLOCK=h_block, W_BLOCK=w_block,
        )
        return out
