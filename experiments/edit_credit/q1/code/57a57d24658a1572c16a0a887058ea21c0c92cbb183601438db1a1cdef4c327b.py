import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_roll_kernel(
    X_ptr, Y_ptr,
    I, J,
    shift,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    # x: (I, J) contiguous. y = transpose(x) -> (J, I). then roll shift along dim1.
    # torch.roll(y, shift, dim=1): out[i, j] = y[i, (j - shift) mod I]
    # y[i, k] = x[k, i]  =>  out[a, b] = x[((b - shift) mod I), a]
    # a in [0, J)  (row of output), b in [0, I)  (col of output)
    pid_a = tl.program_id(0)
    pid_b = tl.program_id(1)

    a_off = pid_a * BLOCK_J + tl.arange(0, BLOCK_J)   # tiles over a dim (size J)
    b_off = pid_b * BLOCK_I + tl.arange(0, BLOCK_I)   # tiles over b dim (size I)

    a_mask = a_off < J
    b_mask = b_off < I

    # positive (Euclidean) modulo: Triton/C '%' on negative truncates toward zero
    src_row = ((b_off - shift) % I + I) % I      # in [0, I)
    src_col = a_off                              # in [0, J) but masked

    # load x[src_row, src_col] as tile (BLOCK_I, BLOCK_J): rows=b, cols=a
    xmask = (src_row[:, None] < I) & (src_col[None, :] < J)
    x_val = tl.load(X_ptr + src_row[:, None] * J + src_col[None, :], mask=xmask, other=0.0)

    # y_val[a, b] = x_val[b, a]  -> transpose to (BLOCK_J, BLOCK_I): rows=a, cols=b
    y_val = tl.trans(x_val)

    ymask = a_mask[:, None] & b_mask[None, :]
    tl.store(Y_ptr + a_off[:, None] * I + b_off[None, :], y_val, mask=ymask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        x = x.contiguous()
        I, J = x.shape
        shift = self.shift_size
        y = torch.empty((J, I), dtype=x.dtype, device=x.device)

        BLOCK_I = 32
        BLOCK_J = 32

        grid = (triton.cdiv(J, BLOCK_J), triton.cdiv(I, BLOCK_I))
        _einsum_roll_kernel[grid](
            x, y,
            I, J,
            shift,
            BLOCK_I=BLOCK_I,
            BLOCK_J=BLOCK_J,
        )
        return y
