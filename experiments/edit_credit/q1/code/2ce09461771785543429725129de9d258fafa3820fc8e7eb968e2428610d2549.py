import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Total elements in output: batch * height * width * channels
    # Layout: out[b, h, w, c] = x[b, c, h, w]
    total = batch_size * height * width * channels
    # Loop tiles with a fixed grid of programs
    num_progs = tl.num_programs(0)
    for base in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        # Decompose linear index in output layout [b, h, w, c]
        c = idx % channels
        w = (idx // channels) % width
        h = (idx // (channels * width)) % height
        b = idx // (channels * width * height)
        # Source index in x layout [b, c, h, w]
        src = ((b * channels + c) * height + h) * width + w
        val = tl.load(x_ptr + src, mask=mask, other=0)
        # roll by 1 along dim=1 (the h dimension of output)
        # neighbor: h+1 wrapping around height
        h_next = (h + 1) % height
        src_next = ((b * channels + c) * height + h_next) * width + w
        val_next = tl.load(x_ptr + src_next, mask=mask, other=0)
        result = tl.math.xor(val, val_next)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty_like(x)
        total = batch_size * height * width * channels
        BLOCK = 1024
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            BLOCK=BLOCK,
        )
        return out.permute(0, 3, 1, 2)
