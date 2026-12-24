import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bucketize_kernel(
    X, BND, OUT,
    N,
    NB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    val = tl.load(X + offs, mask=mask, other=0.0)

    # bucketize: count of boundaries strictly less than val
    cnt = tl.zeros((BLOCK,), dtype=tl.int32)
    for i in tl.static_range(NB):
        bnd = tl.load(BND + i)
        cnt += (val < bnd).to(tl.int32)

    tl.store(OUT + offs, cnt, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mode, scale_factor, input_size, bucket_boundaries):
        super().__init__()
        self.mode = mode
        self.scale_factor = scale_factor
        self.input_size = input_size
        self.bucket_boundaries = nn.Parameter(
            torch.tensor(bucket_boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        # upsample exactly as the reference does (same op -> identical values)
        up = F.interpolate(x, scale_factor=self.scale_factor, mode=self.mode)

        N = up.numel()
        NB = self.bucket_boundaries.numel()
        out = torch.empty((N,), dtype=torch.int64, device=x.device)

        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _bucketize_kernel[grid](
            up, self.bucket_boundaries, out,
            N,
            NB=NB,
            BLOCK=BLOCK,
        )
        return out.view(up.shape)
