import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_mean_kernel(X, Out, numel, mask_value, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK
    idx = offs + tl.arange(0, BLOCK)
    mask = idx < numel
    x = tl.load(X + idx, mask=mask, other=0.0)
    sel = tl.where(x >= mask_value, x, 0.0)
    cnt = tl.where(x >= mask_value, 1.0, 0.0)
    tl.atomic_add(Out + 0, tl.sum(sel))
    tl.atomic_add(Out + 1, tl.sum(cnt))


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super(ModelNew, self).__init__()
        self.mask_value = mask_value

    def forward(self, x):
        numel = x.numel()
        out = torch.zeros(2, dtype=torch.float32, device=x.device)
        BLOCK = 256
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _masked_select_mean_kernel[grid](
            x, out, numel, self.mask_value, BLOCK=BLOCK
        )
        s = out[0].item()
        c = out[1].item()
        mean_value = s / c if c != 0 else float('nan')
        return torch.tensor(mean_value, dtype=torch.float32, device=x.device)
