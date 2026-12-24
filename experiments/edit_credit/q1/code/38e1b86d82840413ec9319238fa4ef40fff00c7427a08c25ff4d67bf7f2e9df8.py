import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, N, DIAG_LEN, BLOCK_SIZE: tl.constexpr):
    # Single program: load the min(M,N) diagonal entries of the (M, N) matrix and
    # reduce their arithmetic mean into OUT. Diagonal entry i lives at linear i * N + i.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < DIAG_LEN
    idx = offs * N + offs
    vals = tl.load(X + idx, mask=mask, other=0.0)
    acc = tl.sum(vals)
    mean = acc / DIAG_LEN
    tl.store(OUT, mean)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x2 = x
        M = x2.shape[0]
        N = x2.shape[1]
        diag_len = M if M <= N else N
        out = torch.empty((), device=x2.device, dtype=x2.dtype)
        BLOCK_SIZE = triton.next_power_of_2(diag_len)
        if BLOCK_SIZE < 8:
            BLOCK_SIZE = 8
        _diag_mean_kernel[(1,)](x2, out, N, diag_len, BLOCK_SIZE=BLOCK_SIZE)
        return out
