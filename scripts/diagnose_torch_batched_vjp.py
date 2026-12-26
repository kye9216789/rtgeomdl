"""Run with Python and PyTorch alone to compare CPU AOT cotangent layouts."""

import torch


def transposed_sine(x):
    return x.sin().transpose(-1, -2)


def main():
    print("PyTorch", torch.__version__)
    x = torch.linspace(-1, 1, 36, dtype=torch.float64).reshape(2, 2, 9).requires_grad_()
    y = torch.compile(transposed_sine, backend="aot_eager", fullgraph=True)(x)
    seeds = torch.arange(3 * y.numel(), dtype=x.dtype).cos().reshape(3, *y.shape)
    matched = seeds.transpose(-1, -2).contiguous().transpose(-1, -2)
    torch.testing.assert_close(matched, seeds)
    expected = seeds.transpose(-1, -2) * x.detach().cos()
    serial = torch.stack([torch.autograd.grad(y, x, s, retain_graph=True)[0] for s in seeds])
    torch.testing.assert_close(serial, expected)
    print("Serial VJPs passed, output stride", y.stride(), flush=True)
    for vectors in (matched, seeds):
        print("Testing seed stride", vectors[0].stride(), flush=True)
        (grad,) = torch.autograd.grad(y, x, vectors, is_grads_batched=True, retain_graph=True)
        torch.testing.assert_close(grad, expected)
        print("Batched VJP passed", flush=True)


if __name__ == "__main__":
    main()
