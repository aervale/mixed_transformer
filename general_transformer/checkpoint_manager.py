import torch

def save_checkpoint(file_name, model, optimizer, scheduler, best_ave_loss, config):
  checkpoint = {
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": scheduler.state_dict(),
    "best_ave_loss": best_ave_loss,
    "config": config
  }
  torch.save(checkpoint, file_name)

def load_checkpoint(file_name, model, optimizer, scheduler=None, map_location="cpu"):
  try:
    checkpoint = torch.load(file_name, map_location=map_location)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None:
      scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint["best_ave_loss"], checkpoint["config"]
  except FileNotFoundError:
    print("File was not found, starting from scratch.")
    return float("inf")