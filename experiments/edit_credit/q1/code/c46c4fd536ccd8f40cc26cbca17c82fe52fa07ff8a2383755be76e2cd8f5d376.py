import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_flat_kernel(X, Out, R, total, BLOCK: tl.constexpr):
    # Each source element x[k] is duplicated R times in the flattened output:
    # out[k*R + j] = x[k] for j in [0, R).  One program handles one source elem.
    pid = tl.program_id(0)
    x = tl.load(X + pid)
    offs = pid * R + tl.arange(0, BLOCK)
    mask = offs < total
    tl.store(Out + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        x = torch.clone(x)
        n = x.numel()
        out = torch.empty(n * R, device=x.device, dtype=x.dtype)
        K = triton.next_power_of_2(R)
        _repeat_interleave_flat_kernel[(n,)](x, out, R, n * R, BLOCK=K)
        return out
