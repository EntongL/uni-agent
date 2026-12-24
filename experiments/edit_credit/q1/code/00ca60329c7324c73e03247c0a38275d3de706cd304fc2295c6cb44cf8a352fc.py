import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, K, stride_diag, Kf, BLOCK_SIZE: tl.constexpr):
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in tl.range(0, K, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < K
        ptrs = X + offs * stride_diag
        vals = tl.load(ptrs, mask=mask, other=0.0)
        acc += vals.to(tl.float32)
    total = tl.sum(acc)
    mean = total / Kf
    tl.store(OUT, mean)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x2 = x.contiguous()
        if x2.dim() == 1:
            M = x2.shape[0]
            N = M
            s0 = x2.stride(0)
            s1 = 1
        else:
            M = x2.shape[0]
            N = x2.shape[1]
            s0 = x2.stride(0)
            s1 = x2.stride(1)
        K = M if M < N else N
        stride_diag = s0 + s1
        out = torch.empty((), dtype=x2.dtype, device=x2.device)
        Kf = float(K) if K != 0 else 1.0
        BLOCK_SIZE = 128
        _diag_mean_kernel[(1,)](x2, out, K, stride_diag, Kf, BLOCK_SIZE=BLOCK_SIZE)
        return out
