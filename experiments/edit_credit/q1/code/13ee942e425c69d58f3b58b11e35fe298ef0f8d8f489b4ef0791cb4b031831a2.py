import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, channels, height, width,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # output layout: (batch, height, width, channels)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1)%channels, h, w]
    total = channels * height * width
    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        c = idx % channels
        hw = idx // channels
        w = hw % width
        h = hw // width
        b = idx // (channels * height * width)
        # x layout: (batch, channels, height, width)
        # offset = ((b*channels + c)*height + h)*width + w
        off = ((b * channels + c) * height + h) * width + w
        val = tl.load(x_ptr + off, mask=mask, other=0)
        c_next = (c + 1) % channels
        off_next = ((b * channels + c_next) * height + h) * width + w
        val_next = tl.load(x_ptr + off_next, mask=mask, other=0)
        tl.store(out_ptr + idx, val ^ val_next, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels),
                          dtype=x.dtype, device=x.device)
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out, channels, height, width,
            BLOCK=1024,
            num_warps=4,
        )
        return out
