import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_copy_kernel(
    Xp, Yp,
    N1, N2, N3,
    sx1, sx2, sx3,
    sy1, sy2, sy3,
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.arange(0, BLOCK_SIZE)
    for t in tl.range(0, N1 * N2 * N3, BLOCK_SIZE):
        i = (t + base) // (N2 * N3)
        r = (t + base) % (N2 * N3)
        j = r // N3
        k = r % N3
        src = i * sx1 + j * sx2 + k * sx3
        dst = i * sy1 + j * sy2 + k * sy3
        m = (t + base) < (N1 * N2 * N3)
        x = tl.load(Xp + src, mask=m)
        y = tl.ceil(x)
        tl.store(Yp + dst, y, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super().__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        out_shape = torch.cat(x).shape
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        if out.numel() == 0:
            return out
        N1 = out_shape[0]
        N2 = out_shape[1]
        N3 = out_shape[2]
        sx1 = x.stride(0)
        sx2 = x.stride(1)
        sx3 = x.stride(2)
        sy1 = out.stride(0)
        sy2 = out.stride(1)
        sy3 = out.stride(2)
        total = N1 * N2 * N3
        BLOCK_SIZE = 1024
        num_blocks = triton.cdiv(total, BLOCK_SIZE)
        NUM_PROGRAMS = 256
        if num_blocks < NUM_PROGRAMS:
            NUM_PROGRAMS = num_blocks
        _ceil_copy_kernel[(NUM_PROGRAMS,)](
            x, out, N1, N2, N3, sx1, sx2, sx3, sy1, sy2, sy3,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
