import torch
import triton
import triton.language as tl


@triton.jit
def _square_tile_kernel(Xp, Yp, Op,
                        M, K, N,
                        TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    total = M * N
    mask = offs < total
    a = tl.load(Xp + offs, mask=mask)
    b = tl.load(Yp + offs, mask=mask)
    s = a * b
    tl.store(Op + offs, s, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        x = torch.bmm(x, y)
        x = x.square(x)
        x = x.reshape(B, -1)
        yf = y.reshape(B, -1)
        out = torch.empty_like(x)
        tile = 64
        grid = (triton.cdiv(x.numel(), tile),)
        _square_tile_kernel[grid](x, yf, out, M, K, N, TILE=tile)
        return out.reshape(B, M, N)
