import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    X, OUT, mean_val,
    C, HW,
    C0: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid * BLOCK + tl.arange(0, BLOCK)
    mask = n < HW

    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in tl.static_range(C0):
        ptr = X + (c * HW) + n
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        acc += x

    acc = acc / C + mean_val
    tl.store(OUT + n, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = self.flatten(x)
        if self.mean_dim == 1:
            B, C, HW = x.shape
            out = torch.empty((B, HW), dtype=x.dtype, device=x.device)
            C0 = triton.next_power_of_2(C)
            BLOCK = triton.next_power_of_2(HW)
            _flatten_mean_kernel[(B,)](
                x, out, self.mean, C, HW, C0=C0, BLOCK=BLOCK,
            )
            return out

        # Fallback for other mean_dim values
        return torch.mean(x, dim=self.mean_dim) + self.mean
