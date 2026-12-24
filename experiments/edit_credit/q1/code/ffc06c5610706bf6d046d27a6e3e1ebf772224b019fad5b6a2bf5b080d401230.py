import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_roll_kernel(X, Y,
                         R, C,
                         max_val,
                         L, R0, C0,
                         shift,
                         roll_dim,
                         BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    rm = r < R
    cm = c < C
    m = rm[:, None] & cm[None, :]

    # torch.maximum(x, full_like(x, max_val))
    x = tl.load(X + r[:, None] * C + c[None, :], mask=m, other=0.0)
    x = tl.maximum(x, max_val)

    # torch.roll(x, shifts=shift, dims=roll_dim)
    # out[dst] = maxval[(dst - shift) mod dimlen]
    if roll_dim == 0:
        # rolled along row axis (length R)
        src_r = (r - shift) % R
        v = tl.load(X + src_r[:, None] * C + c[None, :],
                    mask=rm[:, None] & cm[None, :], other=0.0)
        v = tl.maximum(v, max_val)
    else:
        # rolled along column axis (length C)
        src_c = (c - shift) % C
        v = tl.load(X + r[:, None] * C + src_c[None, :],
                    mask=rm[:, None] & cm[None, :], other=0.0)
        v = tl.maximum(v, max_val)

    tl.store(Y + r[:, None] * C + c[None, :], v, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super().__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        ndim = x.dim()

        # roll axis (roll_dim) and the orthogonal axis (other)
        if ndim == 1:
            R, C = 1, x.size(0)
            roll_dim = 1
        else:
            R, C = x.size(0), x.size(1)
            roll_dim = self.input_size % 2

        BLOCK_R = 16
        BLOCK_C = 128
        grid = (triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _maximum_roll_kernel[grid](
            x, out, R, C, self.max_val,
            R, C, C, self.shift_amount, roll_dim,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return out
