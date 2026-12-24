import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(x_ptr, out_ptr,
                              R, C, N,
                              BLK: tl.constexpr):
    pid = tl.program_id(0)
    # pid is the output row index in [0, N*R)
    n = pid // R
    m = pid - n * R
    src = (m * R + n) * C
    dst = pid * C
    offs = tl.arange(0, BLK)
    mask = offs < C
    val = tl.load(x_ptr + src + offs, mask=mask)
    tl.store(out_ptr + dst + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        N = x.shape[0]
        C = x.numel() // N
        out = torch.empty((N * R, C), dtype=x.dtype, device=x.device)
        BLK = triton.next_power_of_2(C)
        _repeat_interleave_kernel[(N * R,)](
            x, out, R, C, N, BLK=BLK)
        return out.view((N * R,) + tuple(x.shape[1:]))
