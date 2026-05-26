from main import model
import torch

print(model.generate(torch.zeros((1, 1)), 100))