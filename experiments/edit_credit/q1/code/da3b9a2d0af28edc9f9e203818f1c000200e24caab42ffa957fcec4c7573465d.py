import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(Xp, Yp, Op,
                       M, K, N,
                       BK: tl.constexpr):
    b = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.program_id(2)

    offs_k = tl.arange(0, BK)
    a = tl.load(Xp + (b * M + m) * K + offs_k)
    c = tl.load(Yp + (b * K + n) * N + offs_k)

    acc = tl.dot(tl.expand_dims(a, 0), tl.expand_dims(c, 1))
    out = (acc * acc).to(Op.dtype.element_ty)
    tl.store(Op + (b * M + m) * N + n, out)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        BK = triton.next_power_of_2(max(1, K))
        out = torch.bmm(x, y)
        grid = (B, M, N)
        _bmm_square_kernel[grid](x, y, out, M, K, N, BK=BK)
        return out
