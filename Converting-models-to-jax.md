PyTorch is the machine learning framework of choice for many researchers and developers due to its flexibility, ease of use, and dynamic computation graph. It boasts a large ecosystem of established frameworks that facilitate distributed training and hyperparameter tuning. Additionally, it includes high-level abstractions that simplify the development of neural networks.
TorchScript, a subset of PyTorch, enables the creation of serializable and optimizable models which can run independently of Python, making it suitable for deployment in production environments.

JAX, on the other hand, is a library designed for high-performance numerical computing. Its use of pure functions and explicit state management, along with its efficient XLA (Accelerated Linear Algebra) compiler, allows for highly optimized code execution on both CPUs and GPUs, as well as TPU support.

Early in the project we decided that we wanted to implement neural network potentials in PyTorch and develop the MCMC code in JAX. This requires that we either use compiled pytorch models in JAX or translate trained models between frameworks.

First, let's discuss the most obvious approach that doesn't require any translation:
## Overview

### PyTorch models in JAX

- [Pytorch2Jax](https://github.com/subho406/Pytorch2Jax): wraps a PyTorch model in jax/Flax. It uses `dlpack` to convert between pytorch and jax tensors in memory (and on the same device). The wrapper functions are compatible with Jax auto diff.



### Translate between PyTorch and JAX
There are multiple viable possibilities to translate between the frameworks

- [Torch2Jax](https://github.com/samuela/torch2jax) Torch2Jax uses tracing to move JAX values through PyTorch code. This results in a JAX-native computation graph that follows the PyTorch code (it is literally [mapping PyTorch functions to JAX functions](https://github.com/samuela/torch2jax/blob/bd7bd9c95253c89ffb7a25cc0ff2ccb296f6cfbf/torch2jax/__init__.py#L160))

- [Unify framework](https://unify.ai/)
Unify framework lets you write code in Python and convert it to any unified AI framework (JAX, TF, PyTorch, and NumPy). It can convert models from PyTorch to JAX https://unify.ai/docs/ivy/demos/learn_the_basics/04_transpile_code.html
- [Open Neural Network Exchange ](https://onnx.ai/): ONNX is built into PyTorch, so converting a Pytorch model to an ONNX model is trivial. The conversion from ONNX to JAX is doable but not straightforward: https://velog.io/@thdalwh3867/Convert-PyTorch-models-to-Flax

### Torchscript
Regardless of the chosen framework (but the notable expectation of `Pytorch2Jax`), the first step is to apply the Torchscript restrictions imposed on Python and PyTorch.  That means using [torch.jit.script](https://pytorch.org/docs/stable/generated/torch.jit.script.html#torch.jit.script) and [torch.jit.trace](https://pytorch.org/docs/stable/generated/torch.jit.trace.html#torch.jit.trace) to compile the module. Both of these methods generate a torchscript executable, but they impose different limitations on the PyTorch model: `trace` computes a static compute graph as a function of an example input, whereas `script` uses code inspection and is control flow aware.

Neural Network Potentials will perform different compuations as a function of the provided input data. The dimensions of the internal representation necessarily change when using a pairlist with a cutoff. Therefore, the pairlist computation needs to be `jit.script`ed, while other operations can be traced (it is possible to combine `jit.script` and `jit.trace`). But this also means that we might end up with different pairlists/neighborlist implementation --- we have an implementation in `chiron` that is required for the analytical potentials, but we will also need to  

## Experiments

### [Pytorch2Jax](https://github.com/subho406/Pytorch2Jax)

This approach will use the PyTorch backend inside a JAX function or Flex module. It uses `dlpack` to avoid moving PyTorch tensors and JAX arrays between devices when converting from one framework to another.

To use this approach, only minimal modifications were necessary:
The input of every Neural Network is the [NNPInput](https://github.com/choderalab/modelforge/blob/2d6380d9f3f3d635a3f96b8c92b03c77aeae8df3/modelforge/potential/utils.py#L23) data class. The reason why we opted for a class to wrap our input was because we can do extensive input checking and modifications. To ensure that we pass the input that is useable by JAX, we added a method that converts the data class fields to JAX and returns the data class as NamedTuple.

    

