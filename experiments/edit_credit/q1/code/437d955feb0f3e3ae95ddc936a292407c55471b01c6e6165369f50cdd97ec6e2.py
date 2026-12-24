import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_scalar_kernel(x_ptr, t_ptr, out_ptr, inv_n,
                          M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N
    mask = m_mask[:, None] & n_mask[None, :]
    base = offs_m[:, None] * N + offs_n[None, :]
    xv = tl.load(x_ptr + base, mask=mask, other=0.0)
    tv = tl.load(t_ptr + base, mask=mask, other=0.0)
    diff = -xv - tv  # neg(x) - target
    part = tl.sum(tl.abs(diff)) * inv_n
    o = tl.arange(0, 1)
    tl.atomic_add(out_ptr + o, tl.zeros((1,), dtype=xv.dtype) + part)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        M = x.shape[0]
        N = x.shape[1]
        n_elem = M * N

        loss = torch.zeros(1, device=x.device, dtype=x.dtype)
        inv_n = float(1.0) / float(n_elem)
        BM = 32
        BN = 64
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _neg_l1_scalar_kernel[grid](x, target, loss, inv_n, M, N, BM=BM, BN=BN)
        return loss


if __name__ == "__main__":
    import torch.nn.functional as F
    x = torch.randn(64, 128)
    t = torch.randn(64, 128)
    ref = F.l1_loss(torch.neg(x), t)
    mine = ModelNew(128, 128)(x, t)
    print("ref", ref.item(), "mine", mine.item(), "diff", (ref - mine).abs().item())
