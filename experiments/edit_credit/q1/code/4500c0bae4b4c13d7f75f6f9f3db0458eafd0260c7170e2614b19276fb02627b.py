import torch
import triton
import triton.language as tl


@triton.jit
def _identity_kernel(x_ptr, out_ptr, N):
    pid = tl.program_id(0)
    if pid >= N:
        return
    val = tl.load(x_ptr + pid)
    tl.store(out_ptr + pid, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        x_view = x.view(torch.int64)
        out_view = out.view(torch.int64)
        N = x.numel()
        _identity_kernel[(N,)](x_view, out_view, N)
        return out
