import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_reduce_kernel(X, R, Out, N, BLOCK: tl.constexpr):
    # X, R: flat (N,) tensors; Out: scalar mean of smooth_l1_loss(X, R)
    # smooth_l1_loss with reduction='mean': mean( where(|d|<1, 0.5*d^2, |d|-0.5) )
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0)
        r = tl.load(R + idx, mask=mask, other=0.0)
        d = tl.abs(x - r)
        loss = tl.where(d < 1.0, 0.5 * d * d, d - 0.5)
        total += tl.where(mask, loss, 0.0)
    mean = tl.sum(total) / N
    tl.store(Out, mean)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x = torch.split(x, self.split_size, dim=1)
        # Generate the random targets exactly as the reference does, so the
        # RNG stream matches; the smooth_l1_loss reduction itself is in Triton.
        results = []
        for xi in x:
            r = torch.rand_like(xi)
            out = torch.empty(1, device=x.device, dtype=torch.float32)
            n = xi.numel()
            _smooth_l1_reduce_kernel[(1,)](
                xi.reshape(-1), r.reshape(-1), out, n, BLOCK=1024,
            )
            results.append(out)
        return torch.stack(results)
