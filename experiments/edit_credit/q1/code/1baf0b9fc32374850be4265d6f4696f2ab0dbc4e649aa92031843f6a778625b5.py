import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(x_ptr, out_ptr, cols, diag_len):
    i = tl.program_id(0)
    if i < diag_len:
        val = tl.load(x_ptr + i * cols + i)
        result = val == float('-inf')
        tl.store(out_ptr + i, result)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor_shape = tensor_shape

    def forward(self, x):
        rows = x.shape[0]
        cols = x.shape[1]
        diag_len = rows if rows < cols else cols
        out = torch.empty(diag_len, dtype=torch.bool, device=x.device)
        _isneginf_diag_kernel[(diag_len,)](x, out, cols, diag_len)
        return out
