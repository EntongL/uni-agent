import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    total,
    BLOCK: tl.constexpr,
):
    # x layout: (batch, channels, height, width)  contiguous
    # y[b, h, w, c] = x[b, c, h, w] ^ x[b, (c-1)%channels, h, w]
    # out_ptr is the permuted view (shape (B,H,W,C)) backed by a (B,C,H,W)
    # buffer, so its strides are (C*H*W, W, 1, H*W). Store using those.
    total_hw = height * width
    hw = height * width
    chw = channels * height * width

    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)

    for base in range(pid0 * BLOCK, total, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total

        c = idx % channels
        hw_idx = idx // channels
        w = hw_idx % width
        h = hw_idx // width
        b = idx // total_hw

        # read from x (NCHW contiguous)
        offset = ((b * channels + c) * height + h) * width + w
        val = tl.load(x_ptr + offset, mask=mask, other=0)

        prev_c = (c - 1) % channels
        prev_offset = ((b * channels + prev_c) * height + h) * width + w
        prev_val = tl.load(x_ptr + prev_offset, mask=mask, other=0)

        result = val ^ prev_val

        # store into permuted-view buffer (strides: b->chw, h->w, w->1, c->hw)
        out_offset = b * chw + h * width + w + c * hw
        tl.store(out_ptr + out_offset, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        # Allocate a buffer with the permuted view's layout (non-contiguous),
        # matching the reference's torch.permute(x, (0,2,3,1)) view exactly.
        out = torch.empty((batch_size, channels, height, width),
                          dtype=x.dtype, device=x.device).permute(0, 2, 3, 1)
        BLOCK = 1024
        total = batch_size * height * width * channels
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            total,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
