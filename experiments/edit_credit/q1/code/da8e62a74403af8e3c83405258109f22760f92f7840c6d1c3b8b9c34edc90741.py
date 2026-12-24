import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_kernel(X, S, OUT, nfeat, D, BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    m = offs_d < D
    acc = tl.zeros((BLOCK_D,), tl.float32)
    for f in tl.range(0, nfeat):
        acc += tl.load(X + ((b * nfeat + f) * D) + offs_d, mask=m, other=0.0)
    mean = tl.sum(acc, 0) / (nfeat * D)
    for f in tl.range(0, nfeat):
        s = tl.load(S + f)
        tl.store(OUT + (b * nfeat + f), (mean * s).to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.scalar_tensor = torch.scalar_tensor(1.0)
        self.nfeat = num_features

    def forward(self, x):
        x0 = x.contiguous()
        M, nfeat, R, C = x0.shape
        D = R * C
        s2 = self.scalar_tensor.reshape(1).to(x0.device, dtype=torch.float32)
        out = torch.empty((M, 1, 1, 1), device=x0.device, dtype=x0.dtype)
        _mean_dim1_kernel[(M,)](x0, s2, out, nfeat, D,
                                BLOCK_D=triton.next_power_of_2(D))
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    bf = 16
    nf = 3
    m = ModelNew(nf)
    x = torch.randn(bf, nf, 256, 256)
    y = m.forward(x)
    ref = torch.mean(x, dim=1, keepdim=True) * m.scalar_tensor
    print(y.shape, ref.shape, torch.allclose(y, ref), torch.max(torch.abs(y - ref)))
