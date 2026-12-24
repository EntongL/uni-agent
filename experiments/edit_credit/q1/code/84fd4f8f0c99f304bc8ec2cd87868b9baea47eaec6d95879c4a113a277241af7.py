import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, channels, height, width,
                         BLOCK: tl.constexpr):
    # Output keeps the original (batch, channels, height, width) layout.
    # The reference permutes to (batch, height, width, channels) then rolls
    # along dim 1 (the original channel axis). Logically this is:
    #   out[b, c, h, w] = x[b, c, h, w] ^ x[b, (c-1) % channels, h, w]
    pid = tl.program_id(0)
    total = channels * height * width
    for base in range(0, total, BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        c = idx % channels
        rest = idx // channels
        w = rest % width
        h = rest // width
        b = idx // total
        src = idx
        c_prev = (c - 1) % channels
        src_prev = ((b * channels + c_prev) * height + h) * width + w
        v = tl.load(x_ptr + src, mask=mask, other=0)
        v_prev = tl.load(x_ptr + src_prev, mask=mask, other=0)
        tl.store(out_ptr + idx, v ^ v_prev, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (batch,)
        _permute_xor_kernel[grid](x, out, channels, height, width,
                                  BLOCK=BLOCK, num_warps=4)
        return out
