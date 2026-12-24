import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(x_ptr, out_ptr,
                          rows, cols,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < rows
    vals = tl.load(x_ptr + offs * cols + offs, mask=mask)
    isneg = (vals == float("-inf")).to(tl.int8)
    tl.store(out_ptr + offs, isneg, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        rows = x.shape[0]
        cols = x.shape[1]
        out = torch.empty(rows, dtype=torch.int8, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(rows, BLOCK_SIZE),)
        _isneginf_diag_kernel[grid](x, out, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
