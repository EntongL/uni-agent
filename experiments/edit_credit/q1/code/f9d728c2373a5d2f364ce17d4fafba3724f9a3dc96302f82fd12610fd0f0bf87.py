import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, height, width, H_BLOCK: tl.constexpr, W_BLOCK: tl.constexpr):
    # x: [batch, channels, height, width]
    # out: [batch, height, width, channels]
    # After permute to [b, h, w, c], roll along dim=1 (height):
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, c, (h-1) % height, w]
    b = tl.program_id(0)
    hb = tl.program_id(1)
    wb = tl.program_id(2)

    h0 = hb * H_BLOCK
    w0 = wb * W_BLOCK
    h_off = tl.arange(0, H_BLOCK)[:, None]
    w_off = tl.arange(0, W_BLOCK)[None, :]
    h_mask = (h0 + h_off) < height
    w_mask = (w0 + w_off) < width
    mask = h_mask & w_mask

    # current h index
    h_cur = h0 + h_off
    # previous h index (roll by 1 along height)
    h_prev = (h_cur - 1) % height

    in_base = b * (3 * height * width)
    w_idx = w0 + w_off  # [1, W_BLOCK]

    # x[b, c, h, w] for c in {0,1,2}
    idx_cur_0 = h_cur * width + w_idx
    idx_cur_1 = h_cur * width + w_idx
    idx_cur_2 = h_cur * width + w_idx
    idx_prev_0 = h_prev * width + w_idx
    idx_prev_1 = h_prev * width + w_idx
    idx_prev_2 = h_prev * width + w_idx

    v0 = tl.load(x_ptr + in_base + idx_cur_0, mask=mask, other=0)
    v1 = tl.load(x_ptr + in_base + height * width + idx_cur_1, mask=mask, other=0)
    v2 = tl.load(x_ptr + in_base + 2 * height * width + idx_cur_2, mask=mask, other=0)

    p0 = tl.load(x_ptr + in_base + idx_prev_0, mask=mask, other=0)
    p1 = tl.load(x_ptr + in_base + height * width + idx_prev_1, mask=mask, other=0)
    p2 = tl.load(x_ptr + in_base + 2 * height * width + idx_prev_2, mask=mask, other=0)

    out_base = b * (height * width * 3)
    out_idx = h_cur * width + w_idx
    tl.store(out_ptr + out_base + out_idx * 3 + 0, v0 ^ p0, mask=mask)
    tl.store(out_ptr + out_base + out_idx * 3 + 1, v1 ^ p1, mask=mask)
    tl.store(out_ptr + out_base + out_idx * 3 + 2, v2 ^ p2, mask=mask)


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
