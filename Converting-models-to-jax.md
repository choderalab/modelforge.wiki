PyTorch is the machine learning framework of choice for many researchers and developers due to its flexibility, ease of use, and dynamic computation graph. It boasts a large ecosystem of established frameworks that facilitate distributed training and hyperparameter tuning. Additionally, it includes high-level abstractions that simplify the development of neural networks.
TorchScript, a subset of PyTorch, enables the creation of serializable and optimizable models which can run independently of Python, making it suitable for deployment in production environments.

JAX, on the other hand, is a library designed for high-performance numerical computing. Its use of pure functions and explicit state management, along with its efficient XLA (Accelerated Linear Algebra) compiler, allows for highly optimized code execution on both CPUs and GPUs, as well as TPU support.

Early in the project we decided that we wanted to implement neural network potentials in PyTorch and develop the MCMC code in JAX. This requires that we either use compiled pytorch models in JAX or translate trained models between frameworks.

First, let's discuss the most obvious approach that doesn't require any translation:

## PyTorch models in JAX

- [Pytorch2Jax](https://github.com/subho406/Pytorch2Jax): wraps a PyTorch model in jax/Flax. It uses `dlpack` to convert between pytorch and jax tensors in memory (and on the same device). The wrapper functions are compatible with Jax auto diff. This approach requires torch and jax in the same python environment.

## Translate between PyTorch and JAX
There are multiple viable possibilities to translate between the frameworks

- [Torch2Jax](https://github.com/samuela/torch2jax)
- [Unify framework](https://unify.ai/)
- [Open Neural Network Exchange ](https://onnx.ai/)

### Unify framework

### ONNX
