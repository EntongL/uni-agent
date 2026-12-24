import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_mul_kernel(X, S, OUT,
                          N1: tl.constexpr, N2, N3,
                          BLK2: tl.constexpr, BLK3: tl.constexpr):
    pid_b = tl.program_id(0)
    pid2 = tl.program_id(1)
    pid3 = tl.program_id(2)

    offs2 = pid2 * BLK2 + tl.arange(0, BLK2)
    offs3 = pid3 * BLK3 + tl.arange(0, BLK3)
    m2 = offs2 < N2
    m3 = offs3 < N3
    mask23 = m2[:, None] & m3[None, :]

    base = X + (pid_b * N1) * (N2 * N3)
    s = tl.zeros((BLK2, BLK3), dtype=tl.float32)
    for i1 in tl.static_range(N1):
        ptrs = base + (i1 * N2 * N3) + (offs2 * N3)[:, None] + offs3[None, :]
        x = tl.load(ptrs, mask=mask23, other=0.0).to(tl.float32)
        s += x
    s = s / float(N1)
    scalar = tl.load(S)
    out = s * scalar
    optr = OUT + (pid_b * N2 * N3) + (offs2 * N3)[:, None] + offs3[None, :]
    tl.store(optr, out.to(OUT.dtype.element_ty), mask=mask23)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.scalar_tensor = torch.scalar_tensor(1.0)

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N0 = shape[0]
        N1 = shape[1]
        N2 = shape[2]
        N3 = shape[3]
        out = torch.empty((N0, 1, N2, N3), dtype=x.dtype, device=x.device)
        s_dev = self.scalar_tensor.to(device=x.device, dtype=x.dtype)

        BLK2 = 32
        BLK3 = 32
        grid = (N0, triton.cdiv(N2, BLK2), triton.cdiv(N3, BLK3))
        _mean_dim1_mul_kernel[grid](x, s_dev, out, N1, N2, N3,
                                    BLK2=BLK2, BLK3=BLK3)
        return out
