import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(x_ptr, out_ptr,
                              R, C, N,
                              BLK: tl.constexpr):
    pid = tl.program_id(0)
    c = pid % C
    tmp = pid // C
    n = tmp % N
    k = tmp // N
    # source row = k * R + n
    src = (k * R + n) * C + c
    base = k * C + c
    offs = tl.arange(0, BLK)
    for m in range(0, N):
        dst = base + m * C + offs
        val = tl.load(x_ptr + src + offs)
        tl.store(out_ptr + dst, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        N = x.shape[0]
        C = x.numel() // N
        out = torch.empty((N * R, C), dtype=x.dtype, device=x.device)
        BLK = min(triton.next_power_of_2(C), 1024)
        _repeat_interleave_kernel[(N * C,)](
            x, out, R, C, N, BLK=BLK)
        return out.view((N * R,) + tuple(x.shape[1:]))
