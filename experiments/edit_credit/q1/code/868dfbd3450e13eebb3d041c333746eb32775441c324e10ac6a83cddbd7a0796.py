import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(x_ptr, out_ptr, N, COLS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    vals = tl.load(x_ptr + off * COLS + off, mask=mask)
    result = (vals == float('-inf'))
    tl.store(out_ptr + off, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape=None):
        super().__init__()

    def forward(self, x):
        rows, cols = x.shape
        n = rows if rows < cols else cols
        out = torch.empty(n, device=x.device, dtype=torch.bool)
        xx = x.contiguous()
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _isneginf_diag_kernel[grid](xx, out, n, cols, BLOCK=BLOCK)
        return out
