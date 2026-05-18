from data import hp_test, wiki_test, ss_test
from utils import get_batch
import torch

@torch.no_grad()
def test_model(model, split, num_iters):
  model.eval()
  split_dict = {
    "hp": hp_test,
    "wiki": wiki_test,
    "ss": ss_test
  }
  split = split_dict.get(split, None)
  x, y = get_batch(split, num_iters)
  loss, _ = model(x, y)
  return loss.item()