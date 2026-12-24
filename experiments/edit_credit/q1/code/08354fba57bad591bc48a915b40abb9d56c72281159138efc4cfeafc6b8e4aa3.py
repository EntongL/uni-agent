import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    x = tl.load(X + offs * N + offs, mask=mask)
    out = (x == float("-inf")).to(tl.int8)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))
        self.m = tensor_shape[0]

    def forward(self, x):
        x = x.contiguous()
        m = x.shape[0]
        n = x.shape[1]
        out = torch.empty(m, device=x.device, dtype=torch.int8)
        BLOCK_SIZE = triton.next_power_of_2(m)
        _isneginf_diag_kernel[(1,)](x, out, m, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
