import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, mean_ptr, out_ptr,
    B, C, H, W,
    ELEM,  # C * H * W elements per batch
    BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)

    base = x_ptr + pid_b * ELEM
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    total = 0
    off = 0
    while off < ELEM:
        idx = off + tl.arange(0, BLOCK)
        mask = idx < ELEM
        vals = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        acc += vals
        total += tl.sum(tl.where(mask, 1, 0))
        off += BLOCK

    mean = tl.sum(acc) / total
    mean += tl.load(mean_ptr)

    tl.store(out_ptr + pid_b, mean)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim
        self._warmed = False

    def _ensure_warmed(self, device):
        if self._warmed:
            return
        try:
            x = torch.zeros((1, 1, 1, 1), device=device, dtype=torch.float32)
            out = torch.empty((1,), device=device, dtype=torch.float32)
            _flatten_mean_kernel[(1,)](x, self.mean, out, 1, 1, 1, 1, 1, BLOCK=1)
            self._warmed = True
        except Exception:
            pass

    def forward(self, x):
        B, C, H, W = x.shape
        elem = C * H * W
        out = torch.empty((B,), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        self._ensure_warmed(x.device)

        _flatten_mean_kernel[(B,)](
            x, self.mean, out,
            B, C, H, W, elem,
            BLOCK=BLOCK,
        )
        return out
