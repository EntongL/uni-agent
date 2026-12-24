import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_transpose_kernel(
    weight_ptr,    # [N, D] float32 - embedding table
    idx_ptr,       # [M] int64 - token indices
    out_ptr,       # [D, M] float32 - output (transposed embedding)
    D, M,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_d = tl.program_id(0)
    pid_m = tl.program_id(1)

    d_off = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    d_mask = d_off < D
    m_mask = m_off < M

    # Load token indices: shape [BLOCK_M]
    toks = tl.load(idx_ptr + m_off, mask=m_mask, other=0)

    # We want out[d, m] = weight[toks[m], d]
    # weight is [N, D] row-major, so weight[n, d] is at address weight_ptr + n*D + d
    # For each (d, m) pair: address = toks[m] * D + d
    # Build 2D index tensor of shape [BLOCK_D, BLOCK_M]
    gather_addr = d_off[:, None] + toks[None, :] * D
    gather_mask = d_mask[:, None] & m_mask[None, :]

    vals = tl.load(weight_ptr + gather_addr, mask=gather_mask, other=0.0)

    # Store to out[d, m] at address out_ptr + d*M + m
    out_addr = d_off[:, None] * M + m_off[None, :]
    tl.store(out_ptr + out_addr, vals, mask=gather_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        nn.init.normal_(self.weight)
        self._N = num_embeddings
        self._D = embedding_dim

    def forward(self, x):
        x_flat = x.contiguous().view(-1)
        M = x_flat.numel()
        D = self._D
        w = self.weight

        out = torch.empty((D, M), dtype=w.dtype, device=w.device)

        # Use fixed power-of-2 block sizes to avoid min/max calls
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_M = triton.next_power_of_2(M)
        # Cap BLOCK_M at 64 to avoid overly large blocks
        if BLOCK_M > 64:
            BLOCK_M = 64

        grid = (triton.cdiv(D, BLOCK_D), triton.cdiv(M, BLOCK_M))
        _embed_transpose_kernel[grid](
            w, x_flat, out,
            D, M,
            BLOCK_D=BLOCK_D,
            BLOCK_M=BLOCK_M,
        )
        return out
