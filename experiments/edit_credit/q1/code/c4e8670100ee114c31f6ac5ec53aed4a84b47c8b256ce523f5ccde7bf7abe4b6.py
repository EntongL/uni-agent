import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_prod_kernel(x_ptr, out_ptr, N, K, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    x = tl.full((BLOCK_K,), 1.0, tl.float32)
    for i in tl.static_range(BLOCK_K):
        val = tl.load(x_ptr + pid * K + i, mask=i < K, other=1.0)
        x = x * tl.ceil(val)
    prod = tl.sum(x, axis=0)
    tl.store(out_ptr + pid, prod)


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
        _ceil_prod_kernel[(N,)](x, out, N, K, BLOCK_K=BLOCK_K)
        return out.view(shape[:-1] + (1,))
