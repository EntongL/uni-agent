import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_mean_kernel(X, Out, N, mask_value, BLOCK: tl.constexpr):
    total_sum = 0.0
    total_cnt = 0.0
    idx = 0
    while idx < N:
        offs = idx + tl.arange(0, BLOCK)
        x = tl.load(X + offs, mask=offs < N, other=0.0)
        m = x >= mask_value
        total_sum += tl.sum(tl.where(m, x, 0.0), axis=0)
        total_cnt += tl.sum(tl.where(m, 1.0, 0.0), axis=0)
        idx += BLOCK
    mean = tl.where(total_cnt > 0, total_sum / total_cnt, 0.0)
    tl.store(Out + tl.arange(0, 1), tl.broadcast_to(mean, (1,)))


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super(ModelNew, self).__init__()
        self.mask_value = mask_value

    def forward(self, x):
        out = torch.empty(1, dtype=torch.float32, device=x.device)
        n = x.numel()
        x_flat = x.reshape(-1)
        BLOCK = 256
        grid = (1,)
        _masked_select_mean_kernel[grid](
            x_flat, out, n, self.mask_value, BLOCK=BLOCK,
        )
        return out[0]
