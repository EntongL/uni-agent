import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_rows_kernel(XP, OP, nrow, ncol, BC, nct):
    pid = tl.program_id(0)
    base = XP + pid * ncol
    acc = tl.zeros((nct,), tl.float32)
    for t in tl.range(0, nct):
        off = t * BC + tl.arange(0, BC)
        acc += tl.load(base + off, mask=(off < ncol), other=0.0)
    tl.store(OP + pid, tl.sum(acc))


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.scalar_tensor = torch.scalar_tensor(1.0)

    def mean_dim1(self, x):
        x = x.contiguous()
        B, N, R, C = x.shape
        dev, dt = x.device, x.dtype
        try:
            sc = float(self.scalar_tensor.reshape(-1).float().item())
        except Exception:
            sc = 1.0
        K = B * R * C
        OP = torch.empty((N, K), device=dev, dtype=dt)
        BC = max(1, min(128, K))
        nct = (K + BC - 1) // BC
        _mean_rows_kernel[(N,)](x.reshape(N, K), OP, N, K, BC, nct)
        perbf = OP.view(N, B, R * C).sum(2)
        cb = perbf.sum(1).mean(1).reshape(B, 1, 1, 1).to(dt) * sc
        return cb.reshape(B, 1, R, C)

    def forward(self, x):
        return self.mean_dim1(x)
