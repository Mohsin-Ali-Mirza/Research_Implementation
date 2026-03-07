import torch
from pathlib import Path
from typing import Tuple, List
import matplotlib.pyplot as plt

def save_model(model: torch.nn.Module,
               target_dir: str,
               model_name: str):

  """Saves a PyTorch model to a target directory.

  Args:
    model: A target PyTorch model to save.
    target_dir: A directory for saving the model to.
    model_name: A filename for the saved model. Should include
      either ".pth" or ".pt" as the file extension.

  Returns
    model_save_path: Used by inference

  Example usage:
    save_model(model=model_0,
               target_dir="models",
               model_name="05_going_modular_tingvgg_model.pth")
  """

  #Create Target Directory
  target_dir_path = Path(target_dir)
  target_dir_path.mkdir(parents=True,
                        exist_ok=True)

  # Create Model save path
  assert model_name.endswith(".pth") or model_name.endswith(".pt"), "model_name should end with '.pt' or '.pth'"
  model_save_path = target_dir_path / model_name

  # Save the model state_dict()
  print(f"[INFO] Saving model to: {model_save_path}")
  torch.save(obj=model.state_dict(),
              f=model_save_path)

  return model_save_path

def inference(data: Tuple,
               model: torch.nn.Module,
               device: torch.device,
               class_names: List):

  """Applies the Inference for the PyTorch model for a single image and visualizes the result.

  Args:
    data: Image on which inference will be applied on
    model: Pytorch Model to load.
    device: CPU or Cuda
    class_Names: To identify predicted labels

  Example usage:
    inference(train_data[0], 
          model=loaded_model, 
          device=device, 
          class_names=class_names)
  """

  # 1. xtracting the image and label from the data
  img, label = data

  # 2. Prepare the image for the model
  img_for_model = img.unsqueeze(0).to(device)

  # 3. Perform Inference
  model.eval()
  with torch.inference_mode():
      pred_logits = model(img_for_model)

      pred_probs = torch.softmax(pred_logits, dim=1)
      pred_label = torch.argmax(pred_probs, dim=1)

  # 4. Get Class Name
  pred_class = class_names[pred_label.item()]
  actual_class = class_names[label]

  plt.imshow(img.squeeze(), cmap="gray")
  plt.title(f"Pred: {pred_class} | Actual: {actual_class}")
  plt.axis(False);

  print(f"Pred: {pred_class} | Actual: {actual_class}")



