import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Out, R, N, K, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    src = pid // R
    offs = tl.arange(0, BLOCK)
    mask = offs < K
    x = tl.load(X + src * N + offs, mask=mask)
    tl.store(Out + pid * N + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        x = torch.clone(x)
        N = x.numel() // x.shape[0]
        out = torch.empty((x.shape[0] * R,) + tuple(x.shape[1:]),
                          device=x.device, dtype=x.dtype)
        total = x.shape[0] * R
        K = triton.next_power_of_2(N)
        _repeat_interleave_kernel[(total,)](x, out, R, N, K, BLOCK=K)
        return out
