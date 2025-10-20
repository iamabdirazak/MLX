import mlx.core as mlx

a = mlx.Array([1, 2, 3, 4, 5])
b = mlx.Array([10, 20, 30, 40, 50])

c = a + b
print(c)  # Output: [11, 22, 33, 44,

shape = c.shape
print(shape)  # Output: (5,) 55]

dtype = c.dtype
print(dtype)  # Output: int64