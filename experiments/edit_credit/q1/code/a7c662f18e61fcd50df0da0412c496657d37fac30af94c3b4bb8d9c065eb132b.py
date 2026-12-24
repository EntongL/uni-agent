import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    # keep lower triangle (diagonal=0), zero out upper
    keep = cols <= row
    x = tl.where(keep, x, 0.0)
    # sign
    result = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    tl.store(Out + row * N + cols, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        # shape (batch, N, N)
        batch = x.shape[0]
        n = x.shape[1]
        BLOCK = 16
        # row index over batch*N rows
        total_rows = batch * n
        x_2d = x.reshape(total_rows, n)
        out_2d = out.reshape(total_rows, n)

        def grid(meta):
            return (total_rows,)

        _tril_sign_kernel[grid](x_2d, out_2d, n, BLOCK=BLOCK)
        return out
