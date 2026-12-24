import torch
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(x_ptr, out_ptr):
    pid = tl.program_id(0)
    offs = tl.arange(0, 4)
    v = tl.load(x_ptr + pid * 4 + offs)
    cp = tl.cumprod(v, axis=0)
    tl.store(out_ptr + pid, tl.sum(cp, axis=0))
    tl.store(out_ptr + pid + 1, cp)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel() // x.shape[-1]
        out = torch.empty((N * 2, 1), dtype=x.dtype, device=x.device)
        _probe_kernel[(N,)](x, out)
        return out[:N].view(x.shape[:-1] + (1,))
