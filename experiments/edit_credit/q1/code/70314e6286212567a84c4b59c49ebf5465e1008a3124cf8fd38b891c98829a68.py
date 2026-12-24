import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(Xp, Outp, R, C, D, block_size: tl.constexpr):
    r = tl.program_id(0)
    base = r * C * D
    offs_c = tl.arange(0, block_size)
    mask = offs_c < C
    x = tl.load(Xp + base + offs_c * D, mask=mask)
    idx = tl.arange(0, block_size).to(tl.int32)
    order = tl.sort(tl.where(mask, x, tl.full((block_size,), float("-inf"), tl.float32)))
    rank = tl.sum((x[None, :] < order[:, None]).to(tl.int32), 1) + tl.sum(
        ((x[None, :] == order[:, None]) & (idx[None, :] < idx[:, None])).to(tl.int32), 1
    )
    tl.store(Outp + base + offs_c * D, tl.sin(rank.to(tl.float32)), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if self.input_size == 0:
            R, C, D = 1, shape[0], 1
            flat = x.reshape(1, -1, 1)
        elif self.input_size == x.dim() - 1:
            R = x.numel() // x.shape[-1]
            C = x.shape[-1]
            D = 1
            flat = x.reshape(R, C, 1)
        else:
            R = x.numel() // x.shape[self.input_size]
            C = x.shape[self.input_size]
            D = x.numel() // (R * C)
            flat = x.reshape(R, C, D)
        out = torch.empty_like(flat)
        _argsort_sin_kernel[(R,)](flat, out, R, C, D, block_size=C)
        return out.reshape(shape)
