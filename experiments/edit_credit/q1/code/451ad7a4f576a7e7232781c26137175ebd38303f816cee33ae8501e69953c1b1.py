import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, N, K, HAS_ELTS, BLOCK_SIZE: tl.constexpr):
    # X is contiguous row-major 2D (M, N). The main diagonal element (i, i)
    # lives at linear offset i * N + i. A single program tiles the whole
    # diagonal, accumulates sum and element count, then writes mean = sum/cnt.
    base = X
    total = tl.zeros((), dtype=tl.float32)
    cnt = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, K, BLOCK_SIZE):
        idx = start + tl.arange(0, BLOCK_SIZE)
        msk = idx < K
        lin = idx * N + idx
        vals = tl.load(base + lin, mask=msk, other=0.0)
        total += tl.sum(vals)
        cnt += tl.sum(tl.where(msk, 1.0, 0.0))
    if HAS_ELTS:
        res = total / cnt
    else:
        res = float("nan")
    tl.store(OUT, res)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        xc = x.contiguous()
        M = xc.shape[0]
        N = xc.shape[1]
        # diagonal length without calling the min() builtin
        K = M if M < N else N
        HAS_ELTS = 1 if (K > 0) else 0
        out = torch.empty((), device=xc.device, dtype=torch.float32)
        _diag_mean_kernel[(1,)](xc, out, N, K, HAS_ELTS, BLOCK_SIZE=32)
        return out


def get_inputs():
    return [torch.randn(1, 5)]


def get_init_inputs():
    return [1]
