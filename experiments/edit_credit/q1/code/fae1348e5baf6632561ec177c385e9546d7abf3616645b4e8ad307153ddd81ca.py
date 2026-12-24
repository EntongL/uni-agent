import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bucketize_kernel(
    x_ptr,
    out_ptr,
    boundaries_ptr,
    N,
    NUM_BOUNDARIES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # bucketize (right=False): count boundaries b such that b <= vals
    bidx = tl.arange(0, NUM_BOUNDARIES)
    bvals = tl.load(boundaries_ptr + bidx)
    # compare each value against each boundary
    cnt = tl.sum((bvals[None, :] <= vals[:, None]).to(tl.int32), axis=1)
    tl.store(out_ptr + offs, cnt, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )
        self._num_boundaries = len(boundaries)

    def forward(self, x):
        x = x.contiguous()
        flat = x.reshape(-1)
        N = flat.numel()
        out = torch.empty(N, dtype=torch.int64, device=x.device)
        BLOCK = 1024
        grid = ((N + BLOCK - 1) // BLOCK,)
        _bucketize_kernel[grid](
            flat,
            out,
            self.boundaries,
            N,
            NUM_BOUNDARIES=self._num_boundaries,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out.reshape(x.shape)
