import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(X, Out, N, K, min_val, max_val, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(X + base + cols, mask=mask, other=float('-inf'))
    for k in range(K):
        top = tl.max(vals)
        idx = tl.argmax(vals, axis=0)
        clipped = tl.minimum(tl.maximum(top, min_val), max_val)
        tl.store(Out + row * K + k, clipped)
        vals = tl.where(cols == idx, float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        N = x.shape[-1]
        rows = x.numel() // N
        x_flat = x.reshape(rows, N)
        out = torch.empty((rows, self.k), dtype=x.dtype, device=x.device)
        grid = (rows,)
        _topk_clip_kernel[grid](
            x_flat, out, N, self.k, self.min_val, self.max_val,
            BLOCK=triton.next_power_of_2(N),
        )
        return out
