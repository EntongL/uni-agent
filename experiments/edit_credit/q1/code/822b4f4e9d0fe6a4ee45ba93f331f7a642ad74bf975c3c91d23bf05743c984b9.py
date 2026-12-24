import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _local_topk_kernel(x_ptr, ws_ptr, N, K, BLOCK: tl.constexpr):
    # Each program handles a chunk of the flattened array.
    # Chunk size must fit in BLOCK. Finds local top-K sum contribution.
    # Actually, we can't just sum local top-Ks — we need global top-K.
    # So write local top-K values to workspace for global reduction.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    chunk_size = (N + num_progs - 1) // num_progs
    start = pid * chunk_size
    end = tl.minimum(start + chunk_size, N)

    # Load the chunk into registers. chunk_size <= BLOCK.
    idx = tl.arange(0, BLOCK)
    mask = (start + idx) < end
    v = tl.load(x_ptr + start + idx, mask=mask, other=float('-inf'))
    v = tl.where(tl.isnan(v), float('-inf'), v)

    # Extract top K values by repeated max with masking
    for k_i in tl.range(0, K):
        m = tl.max(v)
        idx_max = tl.argmax(v, axis=0)
        tl.store(ws_ptr + pid * K + k_i, m)
        v = tl.where(idx == idx_max, float('-inf'), v)


@triton.jit
def _global_topk_kernel(ws_ptr, out_ptr, NUM_PROGS, K, BLOCK: tl.constexpr):
    # Reduce workspace (NUM_PROGS x K values) to global top-K sum.
    total_elements = NUM_PROGS * K
    idx = tl.arange(0, BLOCK)
    mask = idx < total_elements
    v = tl.load(ws_ptr + idx, mask=mask, other=float('-inf'))
    v = tl.where(tl.isnan(v), float('-inf'), v)

    total = 0.0
    for k_i in tl.range(0, K):
        m = tl.max(v)
        idx_max = tl.argmax(v, axis=0)
        total += m
        v = tl.where(idx == idx_max, float('-inf'), v)
    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        device = x.device
        NUM_PROGS = 256
        chunk_size = (N + NUM_PROGS - 1) // NUM_PROGS
        BLOCK1 = tl.next_power_of_2(chunk_size)
        ws = torch.empty(NUM_PROGS * self.k, dtype=x.dtype, device=device)
        out = torch.empty(1, dtype=x.dtype, device=device)
        BLOCK2 = tl.next_power_of_2(NUM_PROGS * self.k)
        _local_topk_kernel[(NUM_PROGS,)](x, ws, N, self.k, BLOCK=BLOCK1, num_warps=4)
        _global_topk_kernel[(1,)](ws, out, NUM_PROGS, self.k, BLOCK=BLOCK2, num_warps=4)
        return out[0]
