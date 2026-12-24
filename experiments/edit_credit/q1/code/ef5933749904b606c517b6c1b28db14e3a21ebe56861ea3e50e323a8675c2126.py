import torch
import triton
import triton.language as tl


@triton.jit
def isneginf_diag_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = row * N + row
    x = tl.load(X + offs)
    mask = x == float("-inf")
    tl.store(OUT + row, mask.to(tl.int8))


def _isneginf_diag(x):
    x = x.contiguous()
    M, N = x.shape
    out = torch.empty((M,), dtype=torch.int8, device=x.device)
    isneginf_diag_kernel[(M,)](x, out, M, N, BLOCK_SIZE=1)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(
            torch.tensor(torch.full(tensor_shape, float("-inf")))
        )

    def forward(self, x):
        return _isneginf_diag(x)
