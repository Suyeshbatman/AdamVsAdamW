# import math
# from optim.adam_scratch import AdamScratch, AdamConfig
# from optim.adamw_scratch import AdamWScratch, AdamWConfig

# # Quadratic bowl f(w)=0.5*a*(w-w*)^2 with gradient a*(w-w*)
# a, w_star = 5.0, 3.0
# def grad(w): return [a * (w[0] - w_star)]

# w0 = [0.0]

# adam = AdamScratch(params=w0.copy(), cfg=AdamConfig(lr=1e-2))
# adamw = AdamWScratch(params=w0.copy(), cfg=AdamWConfig(lr=1e-2, weight_decay=0.01))

# for t in range(200):
#     g1 = grad(adam.get_params())
#     adam.step(g1)
#     g2 = grad(adamw.get_params())
#     adamw.step(g2)

# print("Adam    w≈", adam.get_params()[0])
# print("AdamW   w≈", adamw.get_params()[0])
# print("Target  w*=", w_star)


# from models.cnn_mnist import SmallCNN
# import torch

# model = SmallCNN()
# x = torch.randn(4, 1, 28, 28)  # fake MNIST batch
# logits = model(x)
# print("Output shape:", logits.shape)  # expected: (4, 10)

# from models.cnn_mnist import SmallCNN
# import torch
# net = SmallCNN()
# x = torch.randn(4, 1, 28, 28)
# print("Output shape:", net(x).shape)

# import os
# for root, dirs, files in os.walk(".", topdown=True):
#     if ".venv" in dirs: dirs.remove(".venv")
#     level = root.count(os.sep)
#     indent = " " * 4 * (level)
#     print(f"{indent}{os.path.basename(root)}/")
#     for f in files:
#         print(f"{indent}    {f}")