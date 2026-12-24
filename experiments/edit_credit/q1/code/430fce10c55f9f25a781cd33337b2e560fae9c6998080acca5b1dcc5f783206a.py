import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(x_ptr + offs * (N + 1), mask=mask)
    isneginf = (vals == float("-inf")).to(tl.int8)
    tl.store(out_ptr + offs, isneginf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(
            torch.tensor(torch.full(tensor_shape, float("-inf")))
        )

    def forward(self, x):
        N = x.shape[0]
        out = torch.empty((N,), dtype=torch.int8, device=x.device)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isneginf_diag_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
