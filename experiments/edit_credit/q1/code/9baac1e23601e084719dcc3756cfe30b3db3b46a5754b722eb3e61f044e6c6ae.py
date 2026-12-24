import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Out,
                          M, N,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < M
    ptr = X + offs * (N + 1)
    val = tl.load(ptr, mask=valid)
    res = (val == float("-inf")).to(tl.int8)
    tl.store(Out + offs, res, mask=valid)


def _run(x):
    if x.dim() == 1:
        d = x.shape[0]
    else:
        d = min(x.shape[0], x.shape[1])
    out = torch.empty(d, dtype=torch.int8, device=x.device)
    BLOCK_SIZE = 64
    grid = (triton.cdiv(d, BLOCK_SIZE),)
    _isneginf_diag_kernel[grid](x, out, d, x.shape[-1] if x.dim() == 2 else d, BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        return _run(x)
