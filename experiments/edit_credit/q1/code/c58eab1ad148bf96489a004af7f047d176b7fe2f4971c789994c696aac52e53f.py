import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_axis1_kernel(
    x_ptr, s_ptr, out_ptr,
    B, NF, M, N,
    TBLK: tl.constexpr,
):
    # grid = B*M programs (row-per-program); one program handles one (b,i) row:
    # nf-axis1 -> fp32 row (N,) -> / (NF*M) * scalar -> (1,N) -> store flat (B,M,N).
    # out flat numel = B*M*N = rows*N is an EXACT multiple of N -> ZERO out mask.
    # per-program acc = (NF,N) fp32 + row (N,) fp32 + scalar; UB-safe.
    p = tl.program_id(0)
    i = p % M
    b = p // M
    base = (b * NF + i) * N
    r = tl.zeros((N,), dtype=tl.float32)
    for nf in tl.range(NF):
        rr = tl.load(x_ptr + base + nf * M * N + tl.arange(0, N)).to(tl.float32)
        r += rr
    mean = r / (NF * M)
    s = tl.load(s_ptr).to(tl.float32)
    out = mean * s
    op = out_ptr + p * N + tl.arange(0, N)
    tl.store(op, out)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.scalar_tensor = torch.scalar_tensor(1.0)
        self.num_features = num_features

    def forward(self, x):
        B, NF, M, N = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, M, N), device=x.device, dtype=x.dtype)
        sc = self.scalar_tensor
        if sc.device != x.device:
            sc = sc.to(x.device)
        if sc.dtype != torch.float32:
            sc = sc.to(torch.float32)
        if not sc.is_contiguous():
            sc = sc.contiguous()
        rows = B * M
        _mean_axis1_kernel[(rows,)](x, sc, out, B, NF, M, N, TBLK=N)
        return out
