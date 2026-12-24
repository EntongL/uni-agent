import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(xb_ptr, out_ptr, R, S, BLOCK: tl.constexpr):
    # Reproduce torch.argsort(xb, dim=-1, stable=True) then sin of the index.
    #
    # torch.argsort is implemented as a stable sort that assigns a DESCENDING
    # "order rank":  rank[i] = #{j : x[j] > x[i]} + #{j : x[j] == x[i] and j < i}
    # (0 = largest element).  argsort then returns, at position s, the element
    # i with rank[i] == s.  Both are computed here with the comparison matrix
    # oriented as [i, j] (rows = element i, cols = j).
    pid = tl.program_id(0)
    r = pid // S
    s = pid % S

    offs = tl.arange(0, BLOCK)
    mask = offs < S
    xrow = tl.load(xb_ptr + r * S + offs, mask=mask, other=float("-inf"))

    gt = (xrow[:, None] > xrow[None, :]).to(tl.int32)      # [i, j]
    eq = (xrow[:, None] == xrow[None, :]).to(tl.int32)     # [i, j]
    jlt = (offs[None, :] < offs[:, None]).to(tl.int32)     # [i, j]
    rank = tl.sum(gt, 1) + tl.sum(eq * jlt, 1)             # [i]

    hit = (rank == s).to(tl.int32)
    i = tl.sum(hit * offs)
    val = tl.sin(i.to(tl.float32))
    tl.store(out_ptr + r * S + s, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        dim = self.input_size
        if dim == 0:
            R, S = x.shape
            xb = x.contiguous()
            trans = False
        elif dim == 1:
            # sorted axis is the last contiguous dim.  xb[r, s] = x[s, r].
            R, S = x.shape[1], x.shape[0]
            xb = x.t().contiguous()
            trans = True
        else:
            return torch.sin(torch.argsort(x, dim=dim))

        out = torch.empty((R, S), dtype=xb.dtype, device=xb.device)
        BLOCK = triton.next_power_of_2(S)
        grid = (R * S,)
        _argsort_sin_kernel[grid](xb, out, R, S, BLOCK)

        if trans:
            return out.t().contiguous()
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    for dim in (0, 1):
        x = torch.randn(64, 128)
        ref = torch.sin(torch.argsort(x, dim=dim))
        m = ModelNew(dim)
        got = m(x)
        print(dim, "max err", (ref - got).abs().max().item(),
              "shape", tuple(ref.shape), tuple(got.shape))
