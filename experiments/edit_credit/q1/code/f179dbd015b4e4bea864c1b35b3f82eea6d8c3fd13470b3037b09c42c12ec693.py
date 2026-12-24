import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_rows_kernel(Xp, Wp, Bp, Op, eps, R, F, BLOCK_SIZE: tl.constexpr):
    # Per-row LayerNorm. Each program handles one contiguous row of F elements.
    # Rows are stored row-major; row r lives at Xp + r*F .. Xp + r*F + F.
    r = tl.program_id(0)
    row_x = Xp + r * F
    row_o = Op + r * F

    idx = tl.arange(0, BLOCK_SIZE)
    mask = idx < F

    x = tl.load(row_x + idx, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / F
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / F
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(Wp + idx, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(Bp + idx, mask=mask, other=0.0).to(tl.float32)

    y = (x - mean) * rstd * w + b
    tl.store(row_o + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-5):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim))
        self.bias = nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, x):
        emb = self.embedding_dim

        # Reproduce reference `torch.squeeze(x)` shape WITHOUT calling torch.squeeze:
        # drop every size-1 dim. For the episode input (1, 1, emb, 1) this is (emb,).
        squeezed_shape = tuple(d for d in x.shape if d != 1)

        total = x.numel()
        # Feature (normalization) width equals embedding_dim; rows fill the rest.
        F = emb
        R = total // F

        # Row-major contiguous buffer of shape (R, F) feeding the kernel.
        src = x.reshape(total).contiguous()

        out_elems = torch.empty(total, dtype=x.dtype, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(F)
        _ln_rows_kernel[(R,)](
            src, self.weight, self.bias, out_elems, self.eps, R, F,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        # Reference returns the squeezed, normalized tensor of shape squeezed_shape.
        return out_elems.reshape(squeezed_shape)
