import os 

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import dataset

NUM_WORKERS = os.cpu_count()

def create_dataloaders(
        csv_path: str,
        root_dir: str, 
        train_transform: transforms.Compose,
        test_transform: transforms.Compose,
        batch_size: int,
        num_workers: int=NUM_WORKERS
):
    """Creates training and testing DataLoaders.

  Takes in a training directory and testing directory path and turns
  them into PyTorch Datasets and then into PyTorch DataLoaders.

  Args:
    csv_path: Path to CSV file which contains the paths to the train and test images.
    root_dir: Path to root directory.
    train_transform: torchvision transforms to perform on training data.
    test_transform: torchvision transforms to perform on testing data.
    batch_size: Number of samples per batch in each of the DataLoaders.
    num_workers: An integer for number of workers per DataLoader.

  Returns:
    A tuple of (train_dataloader, test_dataloader, class_names).
    Where class_names is a list of the target classes.
    Example usage:
      train_dataloader, test_dataloader, class_names = \
        = create_dataloaders(csv_path=path/to/csv_file,
                             root_dir=path/to/root_dir,
                             train_transform=some_transform,
                             test_transform=some_transform,
                             batch_size=32,
                             num_workers=4)
  """
    train_dataset = dataset.ImagenetteCSVDataset(csv_path, root_dir, is_train=True, transform=train_transform)
    test_dataset = dataset.ImagenetteCSVDataset(csv_path, root_dir, is_train=False, transform=test_transform)

    #Turn Images into data loaders
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    test_dataloader = DataLoader(
        test_dataset, 
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_dataloader, test_dataloader, train_dataset.classes
