import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(X, Out, M, N, diagonal, stride, BLOCK: tl.constexpr):
    # out[r, c] = triu(x)[r, (c - stride) mod N]
    # triu keeps x where src_col - r >= diagonal, else 0
    r = tl.program_id(0)
    c0 = tl.program_id(1) * BLOCK
    cols = c0 + tl.arange(0, BLOCK)
    mask = cols < N

    src = (cols - stride) % N
    keep = (src - r) >= diagonal
    val = tl.load(X + r * N + src, mask=keep & mask, other=0.0)

    tl.store(Out + r * N + cols, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        if x.dim() == 1:
            M, N = 1, x.shape[0]
        elif x.dim() == 2:
            M, N = x.shape
        else:
            shape = x.shape
            N = shape[-1]
            M = 1
            for s in shape[:-1]:
                M *= s
            x2 = x.reshape(M, N)
            out2 = out.reshape(M, N)
            self._launch(x2, out2, M, N)
            return out
        self._launch(x, out, M, N)
        return out

    def _launch(self, x2, out2, M, N):
        BLOCK = triton.next_power_of_2(N)
        grid = (M, triton.cdiv(N, BLOCK))
        _triu_roll_kernel[grid](
            x2, out2, M, N, self.diagonal, self.stride, BLOCK=BLOCK,
        )
