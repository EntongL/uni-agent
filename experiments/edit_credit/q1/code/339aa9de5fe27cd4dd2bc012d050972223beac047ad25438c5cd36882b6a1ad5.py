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
    total = batch_size * height * width * channels

    for start in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total

        # Decompose idx into (b, h, w, c) in the output layout (b, h, w, c)
        c = idx % channels
        w = (idx // channels) % width
        h = (idx // (channels * width)) % height
        b = idx // (channels * width * height)

        # x_perm[b, h, w, c] = x[b, c, h, w]
        x_off = ((b * channels + c) * height + h) * width + w
        val = tl.load(x_ptr + x_off, mask=mask, other=0)

        # roll(shifts=1, dims=1) on permuted tensor:
        # rolled[b, h, w, c] = perm[b, (h-1+H)%H, w, c] = x[b, c, (h-1+H)%H, w]
        h_prev = (h - 1 + height) % height
        x_off_prev = ((b * channels + c) * height + h_prev) * width + w
        val_prev = tl.load(x_ptr + x_off_prev, mask=mask, other=0)

        result = val ^ val_prev
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            BLOCK=BLOCK,
        )
        return out
