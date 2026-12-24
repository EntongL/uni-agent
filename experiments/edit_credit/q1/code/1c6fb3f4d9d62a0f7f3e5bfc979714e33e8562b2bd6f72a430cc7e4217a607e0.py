import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_diag_kernel(
    x_ptr,
    out_ptr,
    half_n: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """
    x: [1, 2*half_n] input tensor
    out: [half_n, half_n] diagonal matrix output

    Each program handles one diagonal element i:
      glu_val = x[0, i] * sigmoid(x[0, i + half_n])
      out[i, i] = glu_val
      out[i, j] = 0 for j != i
    """
    pid = tl.program_id(0)

    # Compute GLU value for this diagonal element
    a_val = tl.load(x_ptr + pid)
    b_val = tl.load(x_ptr + half_n + pid)
    glu_val = a_val * tl.sigmoid(b_val)

    # Store the full row: out[pid, :]
    # Diagonal element at column pid gets glu_val, rest get 0
    cols = tl.arange(0, BLOCK_H)
    row_ptr = out_ptr + pid * half_n + cols
    mask = cols < half_n
    # Set diagonal: where col == pid, value = glu_val; else 0
    is_diag = (cols == pid)
    vals = tl.where(is_diag, glu_val, tl.zeros((BLOCK_H,), dtype=x_ptr.dtype.element_ty))
    tl.store(row_ptr, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.input_size = input_size
        self.dim = dim
        self.half_n = input_size // 2

    def forward(self, x):
        half_n = self.half_n
        # x shape: [1, input_size] = [1, 2*half_n]
        # output shape: [half_n, half_n]
        out = torch.zeros(half_n, half_n, dtype=x.dtype, device=x.device)

        # Need BLOCK_H >= half_n and power of 2
        BLOCK_H = triton.next_power_of_2(half_n)

        # Launch one program per diagonal element
        grid = (half_n,)
        _glu_diag_kernel[grid](x, out, half_n, BLOCK_H=BLOCK_H)

        return out
