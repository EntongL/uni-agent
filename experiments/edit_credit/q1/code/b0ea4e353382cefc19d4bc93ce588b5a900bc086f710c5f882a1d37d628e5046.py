import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_cosine_kernel(x_ptr, alpha_ptr, out_ptr, C, M, BLOCK_SIZE: tl.constexpr):
    # Fused PReLU + F.cosine_similarity(y, y, dim=1).
    # x layout: (B, C, H, W) flattened to (B, C, M) with M = H*W.
    # PReLU uses alpha indexed by C, broadcast over (B, H, W): y[b,c,w] = x if x>=0 else alpha[c]*x.
    # cosine_similarity(y, y, dim=1) reduces over C for each (b, w):
    #   out[b,w] = dot_c(y_c,y_c) / (norm_c(y_c) * norm_c(y_c))   (== 1.0 for nonzero vectors)
    # Each program handles one b and loops over w (tiled) and c.
    b = tl.program_id(0)
    base = b * C * M
    for w0 in tl.range(0, M, BLOCK_SIZE):
        w = w0 + tl.arange(0, BLOCK_SIZE)
        wm = w < M
        dot = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        norm = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for c in tl.range(0, C):
            a = tl.load(alpha_ptr + c)
            # element (b, c, w) is at flat index b*C*M + c*M + w
            x = tl.load(x_ptr + base + c * M + w, mask=wm, other=0.0).to(tl.float32)
            y = tl.where(x >= 0, x, a * x)
            yy = y * y
            dot += yy
            norm += yy
        val = dot / (tl.sqrt(norm) * tl.sqrt(norm))
        tl.store(out_ptr + b * M + w, val, mask=wm)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, alpha_init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters, init=alpha_init)

    def forward(self, x):
        dev = x.device
        alpha = self.prelu.weight.to(dev)
        B, C, H, W = x.shape
        M = H * W
        x2 = x.reshape(B, C, M)
        out = torch.empty((B, M), device=dev, dtype=x.dtype)
        _prelu_cosine_kernel[(B,)](x2, alpha, out, C, M, BLOCK_SIZE=32)
        return out.reshape(B, H, W)
