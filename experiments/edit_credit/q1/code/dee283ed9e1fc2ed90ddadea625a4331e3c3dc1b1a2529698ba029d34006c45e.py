import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(x_ptr, out_ptr, N, R, C, BLOCK_SIZE: tl.constexpr):
    # x is a contiguous 2-D tensor of logical size R x C (after removing all
    # size-1 dimensions).  We gather the diagonal of diag(squeeze(x)):
    #   - square  (R == C == N):  out[i] = x[i, i]
    #   - 1-D    (R == 1 or C == 1): out[i] = x[i]  (identity)
    # The loop is driven by the number of valid diagonal elements N so that a
    # single kernel handles both cases without host-side branching.
    n = tl.program_id(0)
    if R == C:
        val = tl.load(x_ptr + n * (C + 1))
    else:
        val = tl.load(x_ptr + n)
    tl.store(out_ptr + n, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        # Drop every size-1 dimension (torch.squeeze semantics).
        kept = [s for s in shape if s != 1]
        if len(kept) == 2:
            r, c = kept
            n = r if r == c else max(r, c)
        elif len(kept) == 1:
            r = c = 1
            n = kept[0]
        else:
            # degenerate / 0-d: identity on the single remaining element
            r = c = 1
            n = 1
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        grid = (n,)
        _diag_kernel[grid](x, out, n, r, c, BLOCK_SIZE=1)
        return out
