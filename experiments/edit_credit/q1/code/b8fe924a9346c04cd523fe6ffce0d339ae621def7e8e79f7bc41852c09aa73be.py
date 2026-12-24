import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    # element (k, k) is flat index k * N + k
    val = tl.load(x_ptr + offs * (N + 1), mask=mask)
    isneg = val == float("-inf")
    tl.store(out_ptr + offs, isneg.to(tl.int8), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.M = tensor_shape[0]
        self.N = tensor_shape[1]

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty(M, dtype=torch.int8, device=x.device)
        BLOCK_SIZE = 16
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _isneginf_diag_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
