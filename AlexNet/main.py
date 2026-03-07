

import time
import os
import argparse
import torch

from torchvision import transforms
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
import wandb

import model_builder, engine, data_setup ,utils

def main():
    parser = argparse.ArgumentParser(description="Get hyperparameters for training.")

    parser.add_argument("--root_dir", default="./imagenette2-320", type=str, help="Root Directory Path Of Dataset")
    parser.add_argument("--csv_file", default="noisy_imagenette.csv", type=str, help="Name of CSV File which contains the path of the dataset")
    parser.add_argument("--dropout", default=0.5, type=float, help="Dropout Rate")
    parser.add_argument("--lr", default=0.001, type=float, help="Learning Rate")
    parser.add_argument("--num_epochs", default=3, type=int, help="Number Of Epochs")
    parser.add_argument("--batch_size", default=32, type=int, help="Batch Size")

    args = parser.parse_args()

    ## Setup Hyperparameters
    ROOT_DIR = args.root_dir
    CSV_FILE = os.path.join(ROOT_DIR, args.csv_file)
    DROPOUT = args.dropout
    LEARNING_RATE = args.lr
    NUM_EPOCHS = args.num_epochs
    BATCH_SIZE = args.batch_size

    #Steup target device
    device = "cuda" if torch.cuda.is_available() else "cpu"


    unique_id = time.strftime("%d-%m-%Y_%H-%M-%S")
    run_name = f"alexnet-base-{unique_id}"

    wandb.init(
        project="alexnet-imagenette",
        settings=wandb.Settings(start_method="thread"), # More stable for some WSL setups
        name=run_name,
        notes="Testing baseline AlexNet on Imagenette with Adam optimizer",
        tags=["baseline", "adam", "imagenette-10"],
        config={
            "learning_rate": LEARNING_RATE,
            "dropout": DROPOUT,
            "epochs": NUM_EPOCHS,
            "batch_size": BATCH_SIZE,
            "architecture": "AlexNet",
            "dataset": "Imagenette"
        }
    )

    train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    #Subsitute for PCA Augmentation While brilliant, calculating PCA over the whole dataset is computationally annoying and rigid.
        transforms.ColorJitter(
            brightness=0.2,  # Randomly change brightness by +/- 20%
            contrast=0.2,    # Randomly change contrast by +/- 20%
            saturation=0.2,  # Randomly change saturation by +/- 20%
            hue=0.05         # Randomly change hue by +/- 5% (keep this small so greens don't turn purple!)
        ),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Create DataLoaders
    train_loader, test_loader, class_names = data_setup.create_dataloaders(
            csv_path=CSV_FILE,
            root_dir=ROOT_DIR,
            batch_size=64,
            train_transform=train_transform,
            test_transform=test_transform
        )


    ## Creaete Model
    model = model_builder.AlexNet(num_classes=len(class_names), dropout=DROPOUT).to(device)


    # log="all" logs both histograms of parameters and their gradients
    wandb.watch(model, log="all", log_freq=10)

    # Set Loss Function and Optimizer
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),
                                lr=LEARNING_RATE)

    engine.train(model = model,
        train_dataloader = train_loader,
        test_dataloader = test_loader,
        optimizer = optimizer,
        loss_fn = loss_fn,
        epochs= NUM_EPOCHS,
        device = device)


    model_save_path = utils.save_model(model=model,
                target_dir="models",
                model_name="modular.pt")


if __name__ == "__main__":
    main()
