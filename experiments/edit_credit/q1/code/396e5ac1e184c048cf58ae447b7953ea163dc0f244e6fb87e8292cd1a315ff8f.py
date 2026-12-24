import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # x: (batch, channels, height, width) uint8
    # out: (batch, height, width, channels)
    # After permute(0,2,3,1): x_perm[b,h,w,c] = x[b,c,h,w]
    # roll(shifts=1, dims=1) on x_perm rolls along h:
    # out[b,h,w,c] = x[b,c,h,w] ^ x[b,c,(h+1)%height,w]
    pid = tl.program_id(0)
    num_h_blocks = tl.cdiv(height, BLOCK_H)
    num_w_blocks = tl.cdiv(width, BLOCK_W)
    num_hw_blocks = num_h_blocks * num_w_blocks

    for idx in range(pid, batch_size * num_hw_blocks, tl.num_programs(0)):
        b = idx // num_hw_blocks
        hw_idx = idx % num_hw_blocks
        h_block = hw_idx // num_w_blocks
        w_block = hw_idx % num_w_blocks

        h0 = h_block * BLOCK_H
        w0 = w_block * BLOCK_W
        h_offsets = h0 + tl.arange(0, BLOCK_H)
        w_offsets = w0 + tl.arange(0, BLOCK_W)
        h_mask = h_offsets < height
        w_mask = w_offsets < width
        mask = h_mask[:, None] & w_mask[None, :]

        # h_next = (h + 1) % height
        h_next = (h_offsets + 1) % height

        for c in tl.range(0, channels):
            val = tl.load(x_ptr + b * channels * height * width
                          + c * height * width
                          + h_offsets[:, None] * width + w_offsets[None, :],
                          mask=mask, other=0)
            val_next = tl.load(x_ptr + b * channels * height * width
                               + c * height * width
                               + h_next[:, None] * width + w_offsets[None, :],
                               mask=mask, other=0)
            result = val ^ val_next
            tl.store(out_ptr + b * height * width * channels
                     + h_offsets[:, None] * width * channels
                     + w_offsets[None, :] * channels
                     + c,
                     result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels),
                          dtype=x.dtype, device=x.device)
        BLOCK_H = 8
        BLOCK_W = 16
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
