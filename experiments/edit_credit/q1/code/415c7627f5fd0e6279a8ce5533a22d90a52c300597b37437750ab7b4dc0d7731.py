import torch
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(x_ptr, out_ptr):
    pid = tl.program_id(0)
    offs = tl.arange(0, 4)
    v = tl.load(x_ptr + pid * 4 + offs)
    r1 = tl.prod(v, axis=0)
    r2 = tl.prod_int(v, axis=0)
    r3 = tl.prodsum(v, axis=0)
    r4 = tl.cumprod(v, axis=0)
    r5 = tl.associative_scan(v, tl.max, 0)
    r6 = tl.min(v, axis=0)
    r7 = tl.max(v, axis=0)
    tl.store(out_ptr + pid, r1 + r2 + r3 + r4 + r5 + r6 + r7)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        K = x.shape[-1]
        N = x.numel() // K
        out = torch.empty((N, 1), dtype=x.dtype, device=x.device)
        _probe_kernel[(N,)](x, out)
        return out.view(x.shape[:-1] + (1,))
