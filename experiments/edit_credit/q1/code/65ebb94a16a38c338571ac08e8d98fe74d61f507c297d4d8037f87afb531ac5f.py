import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(X, Y, Out, M, N, K):
    b = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)

    m_mask = i < M
    n_mask = j < N

    xrow = X + (b * M + i) * K
    ycol = Y + (b * K + 0) * N + j
    acc = tl.zeros((), dtype=tl.float32)
    for k in range(K):
        k_mask = k < K
        xv = tl.load(xrow + k, mask=m_mask & k_mask, other=0.0)
        yv = tl.load(ycol + k * N, mask=n_mask & k_mask, other=0.0)
        acc += xv * yv

    val = acc * acc
    tl.store(Out + (b * M + i) * N + j, val.to(Out.dtype.element_ty),
             mask=m_mask & n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)
        _bmm_square_kernel[(B, M, N)](x, y, out, M, N, K)
        return out
