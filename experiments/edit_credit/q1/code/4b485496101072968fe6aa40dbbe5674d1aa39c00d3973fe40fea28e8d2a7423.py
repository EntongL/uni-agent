import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, K, T, BLOCK_K: tl.constexpr):
    # X: [R, K, T] contiguous. Reduce min over axis=1 (K). Out: [R, T]
    idx = tl.program_id(0)
    r = idx // T
    t = idx % T
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    x = tl.load(X + (r * K + offs_k) * T + t, mask=mask_k, other=0.0)
    # masked-out lanes must not affect the min; use a large finite sentinel
    x = tl.where(mask_k, x, 1e30)
    row_min = tl.min(x)
    result = row_min * row_min
    tl.store(Out + idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        k = shape[1]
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
        block_k = 16
        while block_k < k:
            block_k *= 2
        _min_mul_kernel[grid](
            x, out, k, t,
            BLOCK_K=block_k,
        )
        return out
