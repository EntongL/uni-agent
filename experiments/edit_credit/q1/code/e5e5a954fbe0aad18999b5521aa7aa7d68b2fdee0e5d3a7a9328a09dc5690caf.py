import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, CD, K, BLOCK_K: tl.constexpr, BLOCK_CD: tl.constexpr):
    # X / Out layout: (A, K, CD) contiguous, where CD = C*D (flattened inner dims).
    # out[a, k, cd] = mish(sum_{j<=k} x[a, j, cd])
    # Tile is [k, cd] (k is the prefix axis). Grid dim 0 = A, dim 1 strided over CD.
    a = tl.program_id(0)
    cd_block = tl.program_id(1)
    k = tl.arange(0, BLOCK_K)
    k_mask = k < BLOCK_K
    for cd_base in range(cd_block * BLOCK_CD, CD, tl.num_programs(1) * BLOCK_CD):
        cd = cd_base + tl.arange(0, BLOCK_CD)
        cd_mask = cd < CD
        mask = k_mask[:, None] & cd_mask[None, :]
        row_base = a * CD * BLOCK_K + cd[None, :]
        acc = tl.zeros([BLOCK_K, BLOCK_CD], dtype=tl.float32)
        for j in range(0, K):
            v = tl.load(X + row_base + j * CD, mask=mask, other=0.0).to(tl.float32)
            acc += tl.where(j <= k[:, None], v, 0.0)
        t = acc * tl.sigmoid(acc)
        tl.store(Out + row_base + k[:, None] * CD, t, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        orig_shape = x.shape
        x = x.contiguous()
        A, K = x.shape[0], x.shape[1]
        CD = x.numel() // (A * K)
        x2 = x.reshape(A, K, CD)
        out2 = torch.empty_like(x2)
        BLOCK_K = triton.next_power_of_2(K)
        BLOCK_CD = 32
        grid = (A, 256)
        _cumsum_mish_kernel[grid](x2, out2, CD, K, BLOCK_K=BLOCK_K, BLOCK_CD=BLOCK_CD)
        return out2.reshape(orig_shape)
