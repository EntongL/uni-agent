import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs * N + offs)
    mask = offs < M
    val = (x == float("-inf")).to(tl.int8)
    tl.store(Out + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.int8, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(M)
        _isneginf_diag_kernel[(1,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape]
