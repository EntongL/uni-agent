import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(x_ptr, y_ptr,
                              N, K,
                              R,
                              BLOCK_K: tl.constexpr):
    n = tl.program_id(0)
    r = tl.program_id(1)
    k0 = tl.program_id(2) * BLOCK_K

    offs = k0 + tl.arange(0, BLOCK_K)
    mask = offs < K

    base = x_ptr + (n * R + r) * K
    x = tl.load(base + offs, mask=mask)
    tl.store(y_ptr + (n * R + r) * K + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = torch.clone(x)
        R = self.repeat_times
        N = x.shape[0]
        K = x[0].numel()

        y = torch.empty((N * R,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)

        x3 = x.view(N, R, K)
        y3 = y.view(N, R, K)

        BLOCK_K = 128
        grid = (N, R, triton.cdiv(K, BLOCK_K))
        _repeat_interleave_kernel[grid](x3, y3, N, K, R, BLOCK_K=BLOCK_K)

        return y
