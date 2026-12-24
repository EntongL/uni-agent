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
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1) % channels, h, w]
    pid = tl.program_id(0)
    # total output elements along (height, width)
    total_hw = height * width
    # each program handles a chunk of hw for all batches/channels
    # Use a 2D tiling over (h, w)
    num_hw_blocks = tl.cdiv(total_hw, BLOCK_H * BLOCK_W)
    for hw_block in range(pid, num_hw_blocks, tl.num_programs(0)):
        h0 = (hw_block * BLOCK_H) // width
        w0 = (hw_block * BLOCK_H) % width
        # Actually let's tile differently: iterate over h and w blocks
        pass

    # Simpler: treat output as flat (batch * height * width * channels)
    # But we need per-element mapping. Let's do a flat loop over output elements.
    total_out = batch_size * height * width * channels
    for i in range(pid * BLOCK_H, total_out, tl.num_programs(0) * BLOCK_H):
        # i indexes into out[b, h, w, c] flattened
        c = i % channels
        hw = (i // channels) % (height * width)
        w = hw % width
        h = (hw // width) % height
        b = i // (channels * height * width)

        # current channel value
        val = tl.load(x_ptr + b * channels * height * width
                        + c * height * width
                        + h * width + w)
        # next channel (roll by 1)
        c_next = (c + 1) % channels
        val_next = tl.load(x_ptr + b * channels * height * width
                            + c_next * height * width
                            + h * width + w)
        tl.store(out_ptr + i, val ^ val_next)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels),
                          dtype=x.dtype, device=x.device)
        total_out = batch_size * height * width * channels
        BLOCK = 256
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            BLOCK_H=BLOCK,
        )
        return out
