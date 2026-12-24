import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Y,
                              R, N0,
                              N1, N2, N3,
                              BLOCK_SIZE: tl.constexpr):
    off = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    f0 = off // (N1 * N2 * N3)
    f1 = (off % (N1 * N2 * N3)) // (N2 * N3)
    f2 = (off % (N2 * N3)) // N3
    f3 = off % N3
    src = ((f0 // R) * N1 + f1) * (N2 * N3) + f2 * N3 + f3
    vals = tl.load(X + src)
    tl.store(Y + off, vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        rt = self.repeat_times
        x = x.contiguous()
        n0, n1, n2, n3 = x.shape
        y = torch.empty((n0 * rt, n1, n2, n3), dtype=x.dtype, device=x.device)
        total = y.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _repeat_interleave_kernel[grid](x, y, rt, n0, n1, n2, n3,
                                        BLOCK_SIZE=BLOCK_SIZE)
        return y
