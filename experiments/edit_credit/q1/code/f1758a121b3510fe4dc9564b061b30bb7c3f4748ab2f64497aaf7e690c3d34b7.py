import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(X, Out, batch_size, height, width,
                         BLOCK: tl.constexpr):
    # X layout: (batch, channels=3, height, width)
    # output layout: (batch, height, width, channels=3)
    # x_perm[b, h, w, c] = X[b, c, h, w]
    # result[b, h, w, c] = x_perm[b, h, w, c] ^ x_perm[b, (h+1)%height, w, c]
    num_programs = tl.num_programs(0)
    total = batch_size * height * width
    hw = height * width
    for base in range(0, total, BLOCK * num_programs):
        idx = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        b = (idx // hw)
        rem = idx % hw
        h = rem // width
        w = rem % width
        # load X[b, c, h, w] for c in 0..2 -> shape (BLOCK, 4)
        offs_c = tl.arange(0, 4)
        cmask = offs_c < 3
        ptr = X + b[:, None] * (3 * hw) + offs_c[None, :] * hw + (h * width + w)[:, None]
        val = tl.load(ptr, mask=mask[:, None] & cmask[None, :], other=0)
        h2 = (h + 1) % height
        ptr2 = X + b[:, None] * (3 * hw) + offs_c[None, :] * hw + (h2 * width + w)[:, None]
        val2 = tl.load(ptr2, mask=mask[:, None] & cmask[None, :], other=0)
        res = val ^ val2
        optr = Out + b[:, None] * (hw * 3) + (h * width + w)[:, None] * 3 + offs_c[None, :]
        tl.store(optr, res, mask=mask[:, None] & cmask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        _permute_xor_kernel[(256,)](
            x, out, batch_size, height, width,
            BLOCK=1024,
        )
        return out
