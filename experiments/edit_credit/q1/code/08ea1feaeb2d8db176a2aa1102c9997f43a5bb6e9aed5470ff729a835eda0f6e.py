import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(xb_ptr, out_ptr, R, S, BLOCK: tl.constexpr):
    # Each program handles one element of the "row-major" buffer xb of shape [R, S],
    # where the last (fastest) dimension S is the axis along which we compute the
    # ascending (stable) rank.  out[r, s] = sin(rank_{within row r}(xb[r, s])).
    pid = tl.program_id(0)
    r = pid // S
    s = pid % S

    offs = tl.arange(0, BLOCK)
    mask = offs < S
    xvec = tl.load(xb_ptr + r * S + offs, mask=mask, other=float("inf"))
    xref = tl.load(xb_ptr + r * S + s)

    less = (xvec < xref).to(tl.int32)
    geq = (xvec >= xref).to(tl.int32)
    rank = tl.sum(less) + tl.sum(geq * (offs <= s).to(tl.int32))

    val = tl.sin(rank.to(tl.float32))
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
