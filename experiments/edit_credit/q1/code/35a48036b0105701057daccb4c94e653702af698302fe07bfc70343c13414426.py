import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_dbg_kernel(X, OUT, B, K, IDX_N,
                    BLOCK_B: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_k = tl.arange(0, BLOCK_K)
    x1 = tl.load(X + (offs_b[:, None] * K) + offs_k[None, :])
    x2 = tl.load(X + (offs_b[:, None] * K) + K + offs_k[None, :])
    sg32 = tl.sigmoid(x2)
    glu32 = x1 * sg32
    x1h = x1.to(tl.float16)
    x2h = x2.to(tl.float16)
    sg16 = tl.sigmoid(x2h.to(tl.float32)).to(tl.float16)
    glu16 = (x1h * sg16).to(tl.float32)
    # columns: 0..127 x1, 128..255 x2, 256..383 sg32, 384..511 glu32, 512..639 glu16
    base = offs_b[:, None] * 640 + offs_k[None, :]
    tl.store(OUT + base, x1)
    tl.store(OUT + base + 128, x2)
    tl.store(OUT + base + 256, sg32)
    tl.store(OUT + base + 384, glu32)
    tl.store(OUT + base + 512, glu16)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        K = x.shape[1] // 2
        out = torch.empty((B, 640), dtype=torch.float32, device=x.device)
        BLOCK_B = 32
        BLOCK_K = 128
        _glu_dbg_kernel[(B // BLOCK_B,)](x, out, B, K, self.index_size,
                                         BLOCK_B=BLOCK_B, BLOCK_K=BLOCK_K)
        return out.cpu()
