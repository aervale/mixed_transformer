from data import hp_test, ss_test#, wiki_test
from utils import get_batch
import torch

@torch.no_grad()
def test_model(model, split, num_iters):
  was_training = model.training
  model.eval()

  split_dict = {
    "hp": hp_test,
    #"wiki": wiki_test,
    "ss": ss_test
  }

  split = split_dict.get(split, None)
  losses = []

  for i in range(num_iters):
    x, y = get_batch(split)
    loss, _ = model(x, y)
    losses.append(loss)

  if was_training:
    model.train()

  return sum(losses) / len(losses)