import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_prod_kernel(x_ptr, out_ptr, K, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * K
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K

    acc = tl.full((BLOCK_K,), 1.0, tl.float64)
    for _ in range(K // BLOCK_K):
        row = tl.load(base + offs, mask=mask, other=1.0)
        row = tl.where(mask, row, 1.0)
        acc = acc * tl.ceil(row)
        base = base + BLOCK_K

    prod = tl.sum(acc, axis=0)
    tl.store(out_ptr + pid, prod.to(out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        K = shape[-1]
        N = x.numel() // K
        out = torch.empty((N, 1), dtype=x.dtype, device=x.device)
        BLOCK_K = triton.next_power_of_2(max(K, 1))
        _ceil_prod_kernel[(N,)](x, out, K, BLOCK_K=BLOCK_K)
        return out.view(shape[:-1] + (1,))
