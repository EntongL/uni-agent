import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr, N, M, shift_n, shift_m,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total elements in dim1 x dim2
    total = N * M
    # each program handles a chunk of the flattened (n, m) space
    # use a 1D grid over the flattened inner dims
    # pid maps to a block of BLOCK elements in the flattened (n,m) space
    offset = pid * BLOCK
    idx = offset + tl.arange(0, BLOCK)
    mask = idx < total
    n = idx // M
    m = idx % M
    # roll: output[n, m] = input[(n - shift_n) % N, (m - shift_m) % M]
    src_n = (n - shift_n) % N
    src_m = (m - shift_m) % M
    # input is 4D: (batch, N, M, K) where K is the last dim
    # x shape: (16, 3, 256, 256), dims=(1,2) so N=3, M=256, K=256
    # We need to handle the batch and K dims too
    # Actually let's reconsider: x is (16, 3, 256, 256)
    # roll along dims 1 and 2 means shifting within the (3, 256) plane for each batch and each K element
    # So we need to iterate over batch (16) and K (256) as well
    # Total elements = 16 * 3 * 256 * 256 = 3145728
    # Let's use a 2D approach: pid over batch*K, inner loop over N*M


@triton.jit
def _roll_sin_kernel2(x_ptr, out_ptr, B, N, M, K, shift_n, shift_m,
                      BLOCK_NM: tl.constexpr, BLOCK_K: tl.constexpr):
    # Grid: (B * K_blocks, )
    # Each program handles one (b, k_block) and loops over N*M
    pid = tl.program_id(0)
    k_blocks = K // BLOCK_K
    b = pid // k_blocks
    k_block = pid % k_blocks
    k_offset = k_block * BLOCK_K

    # Loop over N*M in blocks
    total_nm = N * M
    for nm_start in range(0, total_nm, BLOCK_NM):
        nm_idx = nm_start + tl.arange(0, BLOCK_NM)
        nm_mask = nm_idx < total_nm
        n = nm_idx // M
        m = nm_idx % M
        src_n = (n - shift_n) % N
        src_m = (m - shift_m) % M
        # x layout: (B, N, M, K), contiguous
        # index = ((b * N + src_n) * M + src_m) * K + k
        k_idx = k_offset + tl.arange(0, BLOCK_K)
        src_idx = ((b * N + src_n) * M + src_m) * K + k_idx
        vals = tl.load(x_ptr + src_idx, mask=nm_mask[:, None] & (k_idx < K)[None, :], other=0.0)
        result = tl.sin(vals)
        dst_idx = ((b * N + n) * M + m) * K + k_idx
        tl.store(out_ptr + dst_idx, result, mask=nm_mask[:, None] & (k_idx < K)[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        B, N, M, K = x.shape
        shift_n, shift_m = self.shift_amount
        BLOCK_NM = 256
        BLOCK_K = 32
        k_blocks = K // BLOCK_K
        grid = (B * k_blocks,)
        _roll_sin_kernel2[(grid,)](
            x, out, B, N, M, K, shift_n, shift_m,
            BLOCK_NM=BLOCK_NM, BLOCK_K=BLOCK_K,
        )
        return out
