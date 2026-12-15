import torch
import triton
import triton.language as tl
import triton.runtime.driver as driver


def _num_cores() -> int:
    props = driver.active.utils.get_device_properties(torch.npu.current_device())
    return int(props["num_aicore"])


@triton.jit
def tanh_gate_bwd_kernel(
    go_ptr, gate_ptr, h_ptr, m_ptr, gr_ptr, gh_ptr, gg_ptr, n, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        # Match the reference's bf16 op chain: round back to bf16 after each mul.
        # A single fp32 product then one cast misses the 99% matched-ratio bar.
        go = tl.load(go_ptr + offs, mask=mask, other=0).to(tl.bfloat16)
        gate = tl.load(gate_ptr + offs, mask=mask, other=0).to(tl.bfloat16)
        hidden = tl.load(h_ptr + offs, mask=mask, other=0).to(tl.bfloat16)
        m = tl.load(m_ptr + offs, mask=mask, other=0).to(tl.bfloat16)
        t = tl.math.tanh(gate.to(tl.float32)).to(tl.bfloat16)
        t2 = (t.to(tl.float32) * t.to(tl.float32)).to(tl.bfloat16)
        one_m = (1.0 - t2.to(tl.float32)).to(tl.bfloat16)
        grad_residual = (go.to(tl.float32) * m.to(tl.float32)).to(tl.bfloat16)
        grad_hidden = (
            (go.to(tl.float32) * t.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            * m.to(tl.float32)
        ).to(tl.bfloat16)
        prod = (go.to(tl.float32) * hidden.to(tl.float32)).to(tl.bfloat16)
        prod = (prod.to(tl.float32) * one_m.to(tl.float32)).to(tl.bfloat16)
        grad_gate = (prod.to(tl.float32) * m.to(tl.float32)).to(tl.bfloat16)
        tl.store(gr_ptr + offs, grad_residual, mask=mask)
        tl.store(gh_ptr + offs, grad_hidden, mask=mask)
        tl.store(gg_ptr + offs, grad_gate, mask=mask)


def run(grad_output, gate, hidden_states, mask):
    grad_output = grad_output.contiguous()
    gate = gate.contiguous()
    hidden_states = hidden_states.contiguous()
    mask = mask.contiguous()
    n = grad_output.numel()
    grad_residual = torch.empty_like(grad_output)
    grad_hidden = torch.empty_like(grad_output)
    grad_gate = torch.empty_like(grad_output)
    if n == 0:
        return grad_residual, grad_hidden, grad_gate
    tanh_gate_bwd_kernel[(_num_cores(),)](
        grad_output,
        gate,
        hidden_states,
        mask,
        grad_residual,
        grad_hidden,
        grad_gate,
        n,
        BLOCK=1024,
    )
    return grad_residual, grad_hidden, grad_gate
