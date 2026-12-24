import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(x_ptr, out_ptr, M, N, BM: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BM + tl.arange(0, BM)
    row = offs
    mask = row < M
    xp = x_ptr + row * N + row
    x = tl.load(xp, mask=mask)
    res = tl.where(x == float("-inf"), 1, 0)
    op = out_ptr + row
    tl.store(op, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        BM = 64
        grid = (triton.cdiv(M, BM),)
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        _isneginf_diag_kernel[grid](x, out, M, N, BM=BM)
        return out
