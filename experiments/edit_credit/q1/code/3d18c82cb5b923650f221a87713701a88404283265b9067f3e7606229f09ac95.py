import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_lor_kernel(W, ix, iy, out,
                    N, DIM,
                    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rbase = pid_r * BLOCK_R
    cbase = pid_c * BLOCK_C

    rows = rbase + tl.arange(0, BLOCK_R)
    cols = cbase + tl.arange(0, BLOCK_C)
    rm = rows < N
    cm = cols < DIM
    m2 = rm[:, None] & cm[None, :]

    idx_x = tl.load(ix + rows, mask=rm, other=0)
    idx_y = tl.load(iy + rows, mask=rm, other=0)
    # clamp gathered row indices for masked lanes to avoid OOB W read
    idx_x = tl.where(rm, idx_x, 0)
    idx_y = tl.where(rm, idx_y, 0)

    a = tl.load(W + idx_x[:, None] * DIM + cols[None, :], mask=m2, other=0.0)
    b = tl.load(W + idx_y[:, None] * DIM + cols[None, :], mask=m2, other=0.0)

    nz_a = a != 0
    nz_b = b != 0
    outnz = nz_a | nz_b
    ov = tl.where(outnz, 1.0, 0.0)
    ov = tl.where(m2, ov, 0.0)
    tl.store(out + rows[:, None] * DIM + cols[None, :], ov, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        self.register_buffer("W_emb", torch.zeros(self.vocab_size, self.embedding_dim, dtype=torch.float32))

    def forward(self, x, y):
        dev = x.device
        ix = x.reshape(-1).to(torch.int32)
        iy = y.reshape(-1).to(torch.int32)
        N = ix.numel()
        DIM = self.embedding_dim

        W = self.W_emb.to(dev)
        out = torch.empty((N, DIM), dtype=torch.float32, device=dev)

        BROW = 16
        BCOL = min(max(1, triton.next_power_of_2(DIM)), 256)
        rprog = triton.cdiv(N, BROW)
        cprog = triton.cdiv(DIM, BCOL)
        _emb_lor_kernel[(rprog, cprog)](W, ix, iy, out, N, DIM,
                                        BLOCK_R=BROW, BLOCK_C=BCOL)
        return out
