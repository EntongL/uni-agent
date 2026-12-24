import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    BLOCK: tl.constexpr,
):
    # x: (batch, channels, height, width) uint8
    # out: (batch, height, width, channels)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1) % channels, h, w]
    pid = tl.program_id(0)
    total_out = batch_size * height * width * channels
    for i in range(pid * BLOCK, total_out, tl.num_programs(0) * BLOCK):
        c = i % channels
        hw = (i // channels) % (height * width)
        w = hw % width
        h = (hw // width) % height
        b = i // (channels * height * width)

        val = tl.load(x_ptr + b * channels * height * width
                        + c * height * width
                        + h * width + w)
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
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            BLOCK=256,
        )
        return out
