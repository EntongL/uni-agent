import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(in_ptr, out_ptr, N, stride):
    offs = tl.arange(0, 64)
    mask = offs < N
    vals = tl.load(in_ptr + offs * (stride + 1), mask=mask)
    result = (vals == float('-inf'))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        N = x.shape[0]
        out = torch.empty(N, dtype=torch.bool, device=x.device)
        _isneginf_diag_kernel[(1,)](x, out, N, x.shape[1])
        return out
