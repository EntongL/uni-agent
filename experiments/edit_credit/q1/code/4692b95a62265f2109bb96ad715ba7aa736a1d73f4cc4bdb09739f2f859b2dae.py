import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, channels, height, width,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = channels * height * width
    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        # idx enumerates (b, h, w, c) in the permuted logical order
        c = idx % channels
        hw = idx // channels
        w = hw % width
        h = hw // width
        b = idx // (channels * height * width)
        # x layout: (batch, channels, height, width), contiguous
        # off = ((b*channels + c)*height + h)*width + w
        off = ((b * channels + c) * height + h) * width + w
        val = tl.load(x_ptr + off, mask=mask, other=0)
        c_next = (c + 1) % channels
        off_next = ((b * channels + c_next) * height + h) * width + w
        val_next = tl.load(x_ptr + off_next, mask=mask, other=0)
        tl.store(x_ptr + off, val ^ val_next, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        grid = (256,)
        _permute_xor_kernel[grid](
            x, channels, height, width,
            BLOCK=1024,
            num_warps=4,
        )
        return torch.permute(x, (0, 2, 3, 1))
