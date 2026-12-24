import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(x_ptr, out_ptr, K, N, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    row = tl.load(x_ptr + pid * K + offs, mask=mask, other=1.0)
    c = tl.ceil(row)
    cp = tl.cumprod(c, axis=0)
    tl.store(out_ptr + pid, tl.sum(cp, axis=0))
    tl.store(out_ptr + N + pid, tl.sum(c, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        K = shape[-1]
        N = x.numel() // K
        out = torch.empty((N, 1), dtype=x.dtype, device=x.device)
        _diag_kernel[(N,)](x, out, K, N, BLOCK_K=triton.next_power_of_2(max(K, 1)))
        return out.view(shape[:-1] + (1,))
