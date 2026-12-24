import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(X, Out, batch_size, height, width, BLOCK: tl.constexpr):
    # x layout: (batch, channels, height, width), channels=3, contiguous
    # permute (0,2,3,1) -> (batch, height, width, channels)
    # then roll(shifts=1, dims=1): roll along height axis
    # out[b, h, w, c] = p[b, h, w, c] ^ p[b, (h-1+H)%H, w, c]
    # where p[b, h, w, c] = x[b, c, h, w]
    n_channels = 3
    total = batch_size * height * width
    pid = tl.program_id(0)
    for base in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        b = offs // (height * width)
        rem = offs % (height * width)
        h = rem // width
        w = rem % width
        h_prev = tl.where(h == 0, height - 1, h - 1)
        # p[b, h, w, c] = x[b, c, h, w], index = ((b*3 + c)*H + h)*W + w
        idx_cur = (b * n_channels * height + h) * width + w
        idx_prev = (b * n_channels * height + h_prev) * width + w
        x0 = tl.load(X + idx_cur + 0 * height * width, mask=mask, other=0)
        x1 = tl.load(X + idx_cur + 1 * height * width, mask=mask, other=0)
        x2 = tl.load(X + idx_cur + 2 * height * width, mask=mask, other=0)
        y0 = tl.load(X + idx_prev + 0 * height * width, mask=mask, other=0)
        y1 = tl.load(X + idx_prev + 1 * height * width, mask=mask, other=0)
        y2 = tl.load(X + idx_prev + 2 * height * width, mask=mask, other=0)
        o0 = x0 ^ y0
        o1 = x1 ^ y1
        o2 = x2 ^ y2
        # output index for (b, h, w, c): ((b*H + h)*W + w)*3 + c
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
