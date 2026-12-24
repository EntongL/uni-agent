import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_fmod_kernel(x_ptr, y_ptr, out_ptr, M, N,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK)
    row = pid // num_n_blocks
    col = pid % num_n_blocks

    cols = col * BLOCK + tl.arange(0, BLOCK)
    col_mask = cols < N

    x_val = tl.load(x_ptr + row).to(tl.float32)
    y_vals = tl.load(y_ptr + cols, mask=col_mask, other=0).to(tl.float32)
    res = x_val - y_vals * tl.floor(x_val / y_vals)
    tl.store(out_ptr + row * N + cols, res.to(out_ptr.dtype.element_ty), mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        M = x.numel()
        N = y.numel()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK = 128
        num_n_blocks = triton.cdiv(N, BLOCK)
        grid = (M * num_n_blocks,)
        _meshgrid_fmod_kernel[grid](x, y, out, M, N, BLOCK=BLOCK)
        return out
