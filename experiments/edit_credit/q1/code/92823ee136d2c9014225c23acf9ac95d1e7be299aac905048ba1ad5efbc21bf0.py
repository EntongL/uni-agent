import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(in_ptr, out_ptr, N, stride, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(in_ptr + offs * (stride + 1), mask=mask)
    result = (vals == float('-inf'))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        N = min(x.shape[0], x.shape[1])
        out = torch.empty(N, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isneginf_diag_kernel[grid](x, out, N, x.shape[1], BLOCK_SIZE)
        return out
