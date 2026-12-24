import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(x_ptr, out_ptr, rows, cols, diag_len, BLOCK: tl.constexpr):
    # each program handles one diagonal element index
    idx = tl.program_id(0)
    if idx < diag_len:
        val = tl.load(x_ptr + idx * cols + idx)
        result = tl.math.isnan(val) & (val < 0)  # isneginf: -inf only
        # isneginf is true only for -inf
        result = (val == float('-inf'))
        tl.store(out_ptr + idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()

    def forward(self, x):
        rows, cols = x.shape
        diag_len = min(rows, cols)
        out = torch.empty(diag_len, dtype=torch.bool, device=x.device)
        _isneginf_diag_kernel[(diag_len,)](x, out, rows, cols, diag_len, BLOCK=1)
        return out
