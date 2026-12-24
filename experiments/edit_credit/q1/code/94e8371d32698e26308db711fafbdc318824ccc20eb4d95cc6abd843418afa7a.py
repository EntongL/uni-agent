import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, CD, BLOCK_K: tl.constexpr, BLOCK_CD: tl.constexpr):
    # X / Out layout: (A, K, CD) contiguous, where CD = C*D (flattened inner dims).
    # out[a, k, cd] = mish(sum_{j<=k} x[a, j, cd])
    # Each program handles one 'a' and loops over cd_blocks with a grid-stride loop.
    a = tl.program_id(0)
    cd_block = tl.program_id(1)
    for cd_base in range(cd_block * BLOCK_CD, CD, tl.num_programs(1) * BLOCK_CD):
        cd = cd_base + tl.arange(0, BLOCK_CD)
        cd_mask = cd < CD
        k = tl.arange(0, BLOCK_K)
        k_mask = k < BLOCK_K

        # row pointer: X[a, k, cd] -> X + a*K*CD + k*CD + cd
        ptr = X + a * CD * BLOCK_K + k[:, None] * CD + cd[None, :]
        mask = k_mask[:, None] & cd_mask[None, :]
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)

        s = tl.cumsum(x, axis=0)
        t = s * tl.sigmoid(s)
        tl.store(Out + a * CD * BLOCK_K + k[:, None] * CD + cd[None, :], t, mask=mask)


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
        num_cd_blocks = (CD + BLOCK_CD - 1) // BLOCK_CD
        grid = (A, min(num_cd_blocks, 256))
        _cumsum_mish_kernel[grid](x2, out2, CD, BLOCK_K=BLOCK_K, BLOCK_CD=BLOCK_CD)
        return out2.reshape(orig_shape)
