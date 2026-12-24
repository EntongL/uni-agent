import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, BLOCK_J: tl.constexpr, BLOCK_K: tl.constexpr):
    # Grid: 256 programs
    # x shape: (64, 128, 512, 1024), reduce over dim=1 (k, size 128)
    # out shape: (64, 1, 512, 1024)
    #
    # For fixed (b, i), x[b, :, i, :] is 128*1024 elements.
    # We process (k, j) in blocks of (BLOCK_K, BLOCK_J).
    # Total work items: 64 * 512 * (1024/BLOCK_J) * (128/BLOCK_K)
    # But we need to reduce over all k, so we loop over k chunks.

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    num_j_blocks = 1024 // BLOCK_J
    total_work = 64 * 512 * num_j_blocks

    for work_idx in range(pid, total_work, num_progs):
        j_block = work_idx % num_j_blocks
        bi = work_idx // num_j_blocks
        i = bi % 512
        b = bi // 512

        j_offs = j_block * BLOCK_J + tl.arange(0, BLOCK_J)
        base = b * 128 * 512 * 1024 + i * 1024

        # Reduce over k in chunks of BLOCK_K
        result = tl.full([BLOCK_J], float('-inf'), dtype=tl.float32)
        for k_start in range(0, 128, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            offsets = base + k_offs[:, None] * 512 * 1024 + j_offs[None, :]
            vals = tl.load(x_ptr + offsets)
            chunk_max = tl.max(vals, axis=0)
            result = tl.maximum(result, chunk_max)

        # Sigmoid and store
        y = tl.sigmoid(result)
        out_offsets = b * 512 * 1024 + i * 1024 + j_offs
        tl.store(out_ptr + out_offsets, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty((shape[0], 1, shape[2], shape[3]), dtype=x.dtype, device=x.device)
        BLOCK_J = 64
        BLOCK_K = 32
        grid = (256,)
        _max_sigmoid_kernel[grid](x, out, BLOCK_J=BLOCK_J, BLOCK_K=BLOCK_K)
        return out
