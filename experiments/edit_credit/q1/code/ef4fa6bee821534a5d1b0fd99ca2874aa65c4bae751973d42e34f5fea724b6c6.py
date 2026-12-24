import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, N, D, DINVF,
                      BLOCK_SIZE: tl.constexpr):
    # Single program computes mean of diagonal elements x[i, i] for i in [0, D).
    # X is a 2D row-major tensor with N columns. D = diag length. DINVF = 1.0/D.
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)

    for start in tl.range(0, D, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < D
        # diagonal element x[i, i] is at flat offset i * N + i in row-major layout
        ptr_off = offs * N + offs
        vals = tl.load(X + ptr_off, mask=mask, other=0.0)
        acc += vals

    total = tl.sum(acc, axis=0)
    mean = total * DINVF
    tl.store(OUT, mean)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x2 = x.contiguous()
        if x2.dim() == 1:
            N = x2.shape[0]
            x2 = x2.reshape(1, N)
            M = 1
        else:
            # general: collapse all but last dim into M, last dim is N
            N = x2.shape[-1]
            M = x2.numel() // N
            if x2.dim() != 2:
                x2 = x2.reshape(M, N)

        D = M if M < N else N
        # valid 2D/1D diag length is always >= 1 here
        dinvf = 1.0 / float(D)

        out = torch.empty((), device=x2.device, dtype=x2.dtype)
        BLOCK_SIZE = 32
        _diag_mean_kernel[(1,)](x2, out, N, D, dinvf, BLOCK_SIZE=BLOCK_SIZE)
        return out
