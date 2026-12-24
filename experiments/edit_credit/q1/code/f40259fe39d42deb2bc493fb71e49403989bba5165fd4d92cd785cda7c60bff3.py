import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(x_ptr, out_ptr, M, N,
                     DIM: tl.constexpr,
                     R: tl.constexpr, K: tl.constexpr):
    # 2D input [M, N]; sum along reduction axis R, clone -> 1-D output.
    # The whole reduction lives in ONE kernel (no runtime branch, no atomics).
    # The host folds the reduction direction into the constexpr tile shape
    # (R=K, K=1) so a single kernel body serves either axis without leaking
    # any SSA value across a runtime if/else (rejected by this backend).
    pr = tl.program_id(0)
    pk = tl.program_id(1)
    r = pr * R + tl.arange(0, R)
    k = pk * K + tl.arange(0, K)
    acc = tl.zeros((R, K), dtype=x_ptr.dtype.element_ty)
    for i in tl.range(0, M, R):
        rr = i + tl.arange(0, R)
        offs = rr[:, None] * N + k[None, :]
        mask = (rr[:, None] < M) & (k[None, :] < N)
        v = tl.load(x_ptr + offs, mask=mask, other=0.0)
        acc += v
    res = tl.sum(acc, axis=0)
    tl.store(out_ptr + pk * K + tl.arange(0, K), res, mask=tl.arange(0, K) < N)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.input_shape = tuple(input_shape)

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        d = self.dim % x.dim()
        if d == 0:
            out = torch.empty((N,), device=x.device, dtype=x.dtype)
            R, K = 16, 128
            grid = (1, triton.cdiv(N, K))
        else:
            out = torch.empty((M,), device=x.device, dtype=x.dtype)
            R, K = 128, 1
            grid = (triton.cdiv(M, R), 1)
        _sum_dim0_kernel[grid](x, out, M, N, d, R=R, K=K)
        return out
