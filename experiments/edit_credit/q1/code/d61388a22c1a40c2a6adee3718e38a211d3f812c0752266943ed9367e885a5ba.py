import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, K, S, BLOCK_K: tl.constexpr):
    # X: [R, K, S] contiguous. Reduce min over axis=1 (K). Out: [R, S]
    idx = tl.program_id(0)
    r = idx // S
    s = idx % S
    row_min = float('inf')
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(X + (r * K + offs_k) * S + s, mask=mask_k, other=float('inf'))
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
        s = 1
        for i, v in enumerate(shape):
            if i != 1:
                s *= v
        out_shape = [v for i, v in enumerate(shape) if i != 1]
        out = torch.empty(out_shape, device=x.device, dtype=torch.float32)
        total = 1
        for v in out_shape:
            total *= v
        grid = (total,)
        _min_mul_kernel[grid](
            x, out, k, s,
            BLOCK_K=16,
        )
        return out
