import torch
import triton
import triton.language as tl


@triton.jit
def _bitwise_xor_roll_kernel(
    x_ptr, out_ptr,
    hw,
    CHANNELS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # x: (batch, CHANNELS, hw) contiguous. out: same layout.
    # out[b, c, p] = x[b, c, p] ^ x[b, c, (p+1)%hw]
    pid = tl.program_id(0)
    if pid >= tl.num_programs(0):
        return
    p = pid * BLOCK + tl.arange(0, BLOCK)
    if p >= hw:
        return
    for b in range(0, 1):
        for c in tl.static_range(CHANNELS):
            base = (b * CHANNELS + c) * hw
            cur = tl.load(x_ptr + base + p)
            nxt = tl.load(x_ptr + base + ((p + 1) % hw))
            tl.store(out_ptr + base + p, cur ^ nxt)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, CHANNELS, height, width = x.shape
        hw = height * width
        y = torch.empty_like(x)
        BLOCK = 256
        grid = (hw // BLOCK,)
        _bitwise_xor_roll_kernel[grid](
            x, y, hw,
            CHANNELS=CHANNELS, BLOCK=BLOCK,
            num_warps=8,
        )
        return torch.permute(y, (0, 2, 3, 1))
