import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, K, T, BLOCK_K: tl.constexpr):
    # X: [R, K, T] contiguous. Reduce min over axis=1 (K). Out: [R, T]
    idx = tl.program_id(0)
    r = idx // T
    t = idx % T
    row_min = float('inf')
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(X + (r * K + offs_k) * T + t, mask=mask_k, other=float('inf'))
        row_min = tl.minimum(row_min, tl.min(x))
    result = row_min * row_min
    tl.store(Out + idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        k = shape[1]
        r = shape[0]
        t = 1
        for i, v in enumerate(shape):
            if i != 1:
                t *= v
        out_shape = [v for i, v in enumerate(shape) if i != 1]
        out = torch.empty(out_shape, device=x.device, dtype=torch.float32)
        total = 1
        for v in out_shape:
            total *= v
        grid = (total,)
        _min_mul_kernel[grid](
            x, out, k, t,
            BLOCK_K=16,
        )
        return out
