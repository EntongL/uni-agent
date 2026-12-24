import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(x_ptr, out_ptr, K, N, NEG_INF, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    ptr = x_ptr + offs * (N + 1)
    x = tl.load(ptr, mask=mask)
    res = (x == NEG_INF).to(tl.int8)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))
        self.M = tensor_shape[0]
        self.N = tensor_shape[1]
        self.K = tensor_shape[0] if tensor_shape[0] < tensor_shape[1] else tensor_shape[1]

    def forward(self, x):
        x = x.contiguous()
        K = self.K
        out = torch.empty(K, dtype=torch.int8, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _isneginf_diag_kernel[(1,)](x, out, K, self.N, float("-inf"), BLOCK_SIZE=BLOCK_SIZE)
        return out
