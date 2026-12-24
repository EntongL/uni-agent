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
    # total elements in output = batch_size * height * width * channels
    # We process along the flattened (b, h, w, c) layout.
    # Output index layout: out[b, h, w, c]
    # For each output element at (b, h, w, c):
    #   x_perm[b, h, w, c] = x[b, c, h, w]
    #   rolled along dim 1 (h): x_perm[b, (h+1)%H, w, c] = x[b, c, (h+1)%H, w]
    #   out[b,h,w,c] = x[b,c,h,w] ^ x[b,c,(h+1)%H,w]

    # Total number of output elements
    total = batch_size * height * width * channels

    # Each program handles a chunk of BLOCK elements
    for start in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total

        # Decompose idx into (b, h, w, c)
        c = idx % channels
        w = (idx // channels) % width
        h = (idx // (channels * width)) % height
        b = idx // (channels * width * height)

        # x[b, c, h, w] -> offset in x (layout: b, c, h, w)
        x_off = ((b * channels + c) * height + h) * width + w
        val = tl.load(x_ptr + x_off, mask=mask, other=0)

        # x[b, c, (h+1)%H, w]
        h_next = (h + 1) % height
        x_off_next = ((b * channels + c) * height + h_next) * width + w
        val_next = tl.load(x_ptr + x_off_next, mask=mask, other=0)

        result = val ^ val_next
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty_like(x)
        # Output has same shape as input: (batch, channels, height, width)
        # But we compute in permuted layout (b, h, w, c) and store to out
        # out layout is (b, c, h, w) same as x
        # We need out[b, c, h, w] = x[b,c,h,w] ^ x[b,c,(h+1)%H,w]
        # This is elementwise on the original layout! Just roll along dim=2 (height).
        # Wait - let me re-check.
        # x.permute(0,2,3,1) gives shape (b, h, w, c)
        # roll(shifts=1, dims=1) rolls along h dimension
        # So result[b,h,w,c] = perm[b,h,w,c] ^ perm[b,(h+1)%H,w,c]
        # result[b,h,w,c] = x[b,c,h,w] ^ x[b,c,(h+1)%H,w]
        # result has shape (b, h, w, c)
        # But the reference returns this directly with shape (b, h, w, c)
        # So out should have shape (b, h, w, c)
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            BLOCK=BLOCK,
        )
        return out
