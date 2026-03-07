"""
Trains a PyTorch image classification model using device-agnostic code.
Can be run via command line: 
python train.py --num_epochs 10 --batch_size 32 --lr 0.001 --hidden_units 20
"""

import os
import argparse
import torch

from torchvision import transforms
from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader

import data_setup, engine, model_builder, utils


def main():
    parser = argparse.ArgumentParser(description="Get hyperparameters for training.")

    parser.add_argument("--num_epochs", default=5, type=int, help="Number of epochs to train for")
    parser.add_argument("--batch_size", default=32, type=int, help="Number of samples per batch")
    parser.add_argument("--hidden_units", default=10, type=int, help="Number of kernels in the model")
    parser.add_argument("--lr", default=0.01, type=float, help="Learning rate for optimizer")

    args = parser.parse_args()


    #Setup Hyperparameters
    NUM_EPOCHS = args.num_epochs
    BATCH_SIZE = args.batch_size
    NUM_FILTERS = args.hidden_units
    LEARNING_RATE = args.lr

    #Steup target device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Setup directories

    #Create Transforms
    train_data = datasets.FashionMNIST(
        root="data", # where to download data to?
        train=True, # get training data
        download=True, # download data if it doesn't exist on disk
        transform=ToTensor(), # images come as PIL format, we want to turn into Torch tensors
        target_transform=None # you can transform labels as well
    )

    test_data = datasets.FashionMNIST(
        root="data", # where to download data to?
        train=False, # get training data
        download=True, # download data if it doesn't exist on disk
        transform=ToTensor(), # images come as PIL format, we want to turn into Torch tensors
        target_transform=None # you can transform labels as well
    )

    # Create DataLoaders
    train_dataloader = DataLoader(train_data,
                                batch_size=BATCH_SIZE,
                                shuffle=True)

    test_dataloader = DataLoader(test_data,
                                batch_size=BATCH_SIZE,
                                shuffle=False)

    class_names = train_data.classes

    # Create model
    model = model_builder.TinyVGG(
                    input_shape=1,
                    hidden_units=NUM_FILTERS,
                    output_shape=len(class_names)
                    ).to(device)

    # Set Loss Function and Optimizer
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),
                                lr=LEARNING_RATE)

    engine.train(model=model,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        epochs=NUM_EPOCHS,
        device=device)

    # Save the model
    model_save_path = utils.save_model(model=model,
            target_dir="models",
            model_name="modular.pt")


    # Load a model for Inference
    loaded_model = model_builder.TinyVGG(
                    input_shape=1,
                    hidden_units=NUM_FILTERS,
                    output_shape=len(class_names)
                    ).to(device)

    loaded_model.load_state_dict(torch.load(f = model_save_path,
                                            map_location=torch.device(device=device)))

    utils.inference(train_data[0], 
            model=loaded_model, 
            device=device, 
            class_names=class_names)

if __name__ == "__main__":
    main()
