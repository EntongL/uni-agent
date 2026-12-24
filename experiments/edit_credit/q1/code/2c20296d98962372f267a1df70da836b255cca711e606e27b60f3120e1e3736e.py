import torch
import triton
import triton.language as tl


@triton.jit
def _probe(xp, op, n_out, out_dim, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15, r16, BLOCK_N: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.zeros((BLOCK_N,), tl.float32)
    roff = tl.zeros((BLOCK_N,), tl.float32)
    pos0 = 1
    pos1 = 0
    if pos0 >= 0:
        od0 = tl.load(out_dim + 0)
        rk = offs % od0
        offs = offs // od0
        roff = roff + rk * pos0
    off0 = rk * r1
    off1 = rk * r2
    acc = tl.zeros((BLOCK_N,), tl.float32)
    acc += tl.log(tl.load(xp + off0))
    acc += tl.log(tl.load(xp + off1))
    tl.store(op + roff, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        x2 = x.reshape(-1, -1)
        M, N = x2.shape
        x_flat = x.reshape(-1)
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        op = out.reshape(-1)
        n_out = M * N
        od0 = torch.tensor([N], device=x.device, dtype=torch.int32)
        rk = [torch.tensor([float(v)], device=x.device, dtype=torch.float32) for v in range(1, 17)]
        while len(rk) < 16:
            rk.append(torch.tensor([float(len(rk) + 1)], device=x.device, dtype=torch.float32))
        rk = rk[:16]
        grid = (triton.cdiv(n_out, 128),)
        _probe[grid](x_flat, op, n_out, od0,
                     rk[0], rk[1], rk[2], rk[3], rk[4], rk[5], rk[6], rk[7],
                     rk[8], rk[9], rk[10], rk[11], rk[12], rk[13], rk[14], rk[15],
                     BLOCK_N=128)
        return out
