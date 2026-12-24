import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(x_ptr, thr_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    thr = tl.load(thr_ptr)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + row * N + offs)
    m = x >= thr
    tl.store(out_ptr + row * N + offs, m)


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr, CHUNK: tl.constexpr):
    # Per-row ascending argsort as an exact, integer-valued fp32 output.
    #
    # rank0[i] = #{j: x[j] < x[i]} + #{j<i: x[j]==x[i]}  (the ascending argsort
    # position for distinct values; for ties it is the first position of the tie
    # block, so members of a block share it and it is a permutation of the block's
    # positions).  We compute it with tiny CHUNKxCHUNK int8 tiles so no 256x256
    # intermediate is ever materialised (avoids the device UB overflow).
    #
    # Refinement: within each distinct-value tie block, the block members occupy
    # exactly the consecutive positions [b0, b0+k-1] where b0 = rank0[i].  For a
    # block member i its offset from the block's start position equals the number
    # of same-value members whose original index is smaller than i's, which we
    # obtain from a small (CHUNKxCHUNK) int8 membership matrix of that block.
    #
    # pos is kept as fp32 (exact for every value < 2^24) so the final int64 cast
    # needs no 64-bit local buffer (a 256x256 int64 would overflow the device).
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    xrow = tl.load(x_ptr + base + offs)
    NCH: tl.constexpr = BLOCK_SIZE // CHUNK

    # --- rank0 in small chunks, kept as int8 per chunk (each value < CHUNK) ---
    lt = tl.zeros((BLOCK_SIZE, NCH), dtype=tl.int8)
    eqb = tl.zeros((BLOCK_SIZE, NCH), dtype=tl.int8)
    for c in tl.static_range(NCH):
        x_j = tl.load(x_ptr + base + c * CHUNK + tl.arange(0, CHUNK))
        lt = tl.join(lt, (x_j[None, :] < xrow[:, None]).to(tl.int8))
        eqb = tl.join(eqb, (x_j[None, :] == xrow[:, None]).to(tl.int8))
    # lt = (c, i, ch) -> sum over c  |  eqb = (c, i, ch)
    lt = tl.reshape(tl.permute(lt, (1, 0, 2)), (BLOCK_SIZE, NCH))
    eqb = tl.reshape(tl.permute(eqb, (1, 0, 2)), (BLOCK_SIZE, NCH))
    r0 = tl.sum(lt.to(tl.int32), 1) + tl.sum(eqb.to(tl.int32), 1)

    # --- base of the running fp32 accumulator: block start + 1 for members ---
    r0i = r0.to(tl.int32)
    is_mem = tl.where(r0i < r0, 1, 0)
    pos = r0i.to(tl.float32) + tl.where(is_mem == 1, 1.0, 0.0)

    # --- per distinct-value block: add each member's in-block index offset ---
    for i0 in tl.static_range(NCH):
        ioffs = i0 * CHUNK + tl.arange(0, CHUNK)
        x_i = tl.load(x_ptr + base + ioffs)
        eq_i = (x_i[None, :] == xrow[:, None]).to(tl.int8)          # (CHUNK, BLOCK)
        # block-start test for each member (int32 arithmetic, no int64 buffer)
        bs = (r0i[None, :] == (r0i[ioffs] + 1)[:, None]).to(tl.int8)
        eq_i = tl.where(bs == 1, 0, eq_i)
        mem = tl.reshape(tl.permute(eq_i, (1, 0)), (BLOCK_SIZE, CHUNK))
        mem = mem.to(tl.int32)
        memb = tl.sum(mem, 1)                                          # members per i
        # index offset: #members whose original index < member's index
        idxoff = tl.sum(tl.where(offs[None, :] < ioffs[:, None], mem, 0), 1)
        pos = tl.where(memb == 1, pos + idxoff.to(tl.float32), pos)

    tl.store(out_ptr + base + offs, tl.cast(pos, tl.int64).to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        mask = torch.empty_like(x, dtype=torch.bool)
        thr = torch.tensor(float(self.threshold), device=x.device, dtype=x.dtype)
        _ge_kernel[(B,)](x, thr, mask, N, BLOCK_SIZE=N)
        order = torch.empty_like(x, dtype=torch.float32)
        _argsort_kernel[(B,)](x, order, N, BLOCK_SIZE=N, CHUNK=16)
        return mask, order
