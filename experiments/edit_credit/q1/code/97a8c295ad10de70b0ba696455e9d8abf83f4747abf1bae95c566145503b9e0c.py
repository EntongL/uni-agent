import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(xb_ptr, out_ptr, R, S, BLOCK: tl.constexpr):
    # Stable argsort along the last axis S of xb (shape [R, S]), then sin of the
    # resulting index.  out[r, s] = sin( position s of the stable-ascending
    # argsort permutation of row r ).
    #
    # A stable argsort permutation is the inverse of the stable rank
    #   rank[k] = #{j : x[j] < x[k]} + #{j : x[j] == x[k] and j < k}.
    # For every (r, s) we scan k over the row: when rank[k] == s the element at
    # position s is k.  Uniqueness of the stable permutation makes this
    # unambiguous.
    pid = tl.program_id(0)
    r = pid // S
    s = pid % S

    offs = tl.arange(0, BLOCK)
    mask = offs < S
    xrow = tl.load(xb_ptr + r * S + offs, mask=mask, other=float("inf"))

    # rank[k] for all k (masked entries become +inf -> never match)
    less = (xrow[None, :] < xrow[:, None]).to(tl.int32)
    geq = (xrow[None, :] >= xrow[:, None]).to(tl.int32)
    idxle = (offs[None, :] <= offs[:, None]).to(tl.int32)
    rank = tl.sum(less, 1) + tl.sum(geq * idxle, 1)   # [BLOCK]

    hit = (rank == s).to(tl.int32)
    k = tl.sum(hit * offs)
    val = tl.sin(k.to(tl.float32))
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
