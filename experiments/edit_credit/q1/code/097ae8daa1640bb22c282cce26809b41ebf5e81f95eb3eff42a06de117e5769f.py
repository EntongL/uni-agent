import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, K, S, NUM_SB, BLOCK_S: tl.constexpr):
    # X: [R, K, S] contiguous (S = product of all dims except dim 1).
    # Reduce min over axis=1 (K). Out: [R, S]
    pid = tl.program_id(0)
    r = pid // NUM_SB
    sb = pid % NUM_SB
    s0 = sb * BLOCK_S
    offs_s = s0 + tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    row_min = tl.full([BLOCK_S], float('inf'), dtype=tl.float32)
    for k in range(0, K):
        base = X + (r * K + k) * S
        x = tl.load(base + offs_s, mask=mask_s, other=float('inf'))
        row_min = tl.minimum(row_min, x)
    result = row_min * row_min
    tl.store(Out + r * S + offs_s, result, mask=mask_s)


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
        r = shape[0]
        out_shape = [v for i, v in enumerate(shape) if i != 1]
        out = torch.empty(out_shape, device=x.device, dtype=torch.float32)
        num_sb = (s + 15) // 16
        grid = (r * num_sb,)
        _min_mul_kernel[grid](
            x, out, k, s, num_sb,
            BLOCK_S=16,
        )
        return out
