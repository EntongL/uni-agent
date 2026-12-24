import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, R, S, K, BLOCK_R: tl.constexpr, BLOCK_S: tl.constexpr):
    # X: [R, K, S] contiguous. Reduce min over axis=1 (K). Out: [R, S]
    pid = tl.program_id(0)
    r = pid // S
    s0 = (pid % S) * BLOCK_S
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
        # reduce over dim=1
        shape = list(x.shape)
        k = shape[1]
        out_shape = [s for i, s in enumerate(shape) if i != 1]
        r = out_shape[0]
        s = out_shape[-1]
        out = torch.empty(out_shape, device=x.device, dtype=torch.float32)
        grid = (r * s,)
        _min_mul_kernel[grid](
            x, out, r, s, k,
            BLOCK_R=1, BLOCK_S=16,
        )
        return out
