import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, N, K, BLOCK: tl.constexpr):
    # Global top-K over the entire flattened tensor, then nansum.
    # Strategy: each program handles a tile of the flattened array,
    # finds its local top-K, writes them to a workspace.
    # A second kernel reduces the workspace to the global top-K and sums.
    # For simplicity with K=16 and N=64*128*128=1048576,
    # use a single kernel with grid=1 that loops over the whole array.
    # N=1048576, BLOCK=4096 => 256 iterations. Fine for one program.

    # We maintain a running top-K list in registers.
    # K is small (16), so we can keep K values in an array.
    # Triton doesn't support dynamic arrays, but K is a compile-time constant.
    # Use a 2D approach: keep a buffer of size K, update via comparison.

    # Simpler approach: since we just need the SUM of top K values,
    # and K=16, we can do K passes of "find max, exclude, repeat".
    # Each pass scans N elements. K*N = 16*1048576 = 16M operations.
    # With BLOCK=4096, that's 16*256 = 4096 tile loads. Might be slow but correct.

    # Even simpler: load chunks, maintain running max-heap of size K.
    # Since K=16 is compile-time, unroll.

    # Let's use the iterative max-extraction approach.
    # To exclude previously selected elements, we track their indices.
    # With K=16, we store 16 indices.

    # Actually, the simplest correct approach for global topk sum:
    # Use a two-phase approach within one kernel:
    # Phase 1: find the K-th largest value (threshold) via binary search or sorting.
    # Phase 2: sum all values >= threshold (handling ties).
    # This is complex. Let's just do K passes of max-finding.

    # For K passes, each pass finds the global max of un-selected elements.
    # We track selected indices in a fixed array of size K.

    selected_idx = tl.zeros([K], dtype=tl.int32)
    total = 0.0

    for k_i in tl.range(0, K):
        current_max = float('-inf')
        current_idx = 0
        for off in tl.range(0, N, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < N
            v = tl.load(x_ptr + idx, mask=mask, other=float('-inf'))
            v = tl.where(tl.isnan(v), float('-inf'), v)
            # Exclude previously selected indices
            for j in tl.range(0, k_i):
                v = tl.where(idx == selected_idx[j], float('-inf'), v)
            local_max = tl.max(v)
            if local_max > current_max:
                current_max = local_max
                current_idx = off + tl.argmax(v, axis=0)
        selected_idx[k_i] = current_idx
        total += current_max

    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(1, dtype=x.dtype, device=x.device)
        N = x.numel()
        BLOCK = 4096
        _topk_nansum_kernel[(1,)](x, out, N, self.k, BLOCK=BLOCK, num_warps=8)
        return out[0]
