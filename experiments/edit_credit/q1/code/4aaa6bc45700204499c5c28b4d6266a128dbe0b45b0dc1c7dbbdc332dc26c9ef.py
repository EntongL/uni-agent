import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(X, Out, batch_size, height, width, BLOCK: tl.constexpr):
    # Output layout: (batch, height, width, channels)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1)%channels, h, w]
    # x layout: (batch, channels, height, width), contiguous
    # x[b, c, h, w] index = ((b * channels + c) * height + h) * width + w
    n_channels = 3
    total = batch_size * height * width
    pid = tl.program_id(0)
    # each program handles a tile of BLOCK (b,h,w) positions
    for base in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        b = offs // (height * width)
        rem = offs % (height * width)
        h = rem // width
        w = rem % width
        base_idx = b * n_channels * height * width + h * width + w
        # load x[b, 0, h, w], x[b, 1, h, w], x[b, 2, h, w]
        x0 = tl.load(X + base_idx + 0 * height * width, mask=mask, other=0)
        x1 = tl.load(X + base_idx + 1 * height * width, mask=mask, other=0)
        x2 = tl.load(X + base_idx + 2 * height * width, mask=mask, other=0)
        # out[..., c] = x[c] ^ x[(c+1)%3]
        o0 = x0 ^ x1
        o1 = x1 ^ x2
        o2 = x2 ^ x0
        # output index for (b, h, w, c): ((b * height + h) * width + w) * 3 + c
        out_idx = (b * height + h) * width + w
        tl.store(Out + out_idx * n_channels + 0, o0, mask=mask)
        tl.store(Out + out_idx * n_channels + 1, o1, mask=mask)
        tl.store(Out + out_idx * n_channels + 2, o2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out, batch_size, height, width,
            BLOCK=BLOCK,
        )
        return out
