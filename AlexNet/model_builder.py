
import torch 
import torch.nn as nn

class AlexNet(nn.Module):
    """Creates the Alexnet architecture.

  <ADD DESCRIPTION LATER>

  Args:
    num_classes: An integer indicating number of classes to be classified.
    dropout: An float indicating the dropout rate.
  """


    def __init__(self, num_classes: int = 1000, dropout: float = 0.5) -> None:
        super().__init__()

        self.conv_block1 = nn.Sequential(nn.Conv2d(in_channels=3, out_channels=64, kernel_size=11, stride=4, padding=2),
                                         nn.ReLU(inplace=True),
                                         nn.MaxPool2d(kernel_size=3, stride=2),
                                         )



        self.conv_block2 = nn.Sequential(nn.Conv2d(in_channels=64, out_channels=192, kernel_size=5, padding=2),
                                        nn.ReLU(inplace=True),
                                        nn.MaxPool2d(kernel_size=3, stride=2),
                                        )


        self.conv_block3 = nn.Sequential(nn.Conv2d(in_channels=192, out_channels=384, kernel_size=3, padding=1),
                                          nn.ReLU(inplace=True),
                                        )


        self.conv_block4 = nn.Sequential(nn.Conv2d(in_channels=384, out_channels=256, kernel_size=3, padding=1),
                                         nn.ReLU(inplace=True),
                                        )


        self.conv_block5 = nn.Sequential(nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1),
                                         nn.ReLU(inplace=True),
                                         nn.MaxPool2d(kernel_size=3, stride=2),)


        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        self.fc1 = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256* 6 * 6, 4096),
            nn.ReLU(inplace=True),
            )

        self.fc2 = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
        )

        self.classifier =  nn.Sequential( nn.Linear(4096, num_classes),
                                         )


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block1(x)
        # print(f"Output shape after Conv 1 Block {x.shape}")
        x = self.conv_block2(x)
        # print(f"Output shape after Conv 2 Block {x.shape}")
        x = self.conv_block3(x)
        # print(f"Output shape after Conv 3 Block {x.shape}")
        x = self.conv_block4(x)
        # print(f"Output shape after Conv 4 Block {x.shape}")
        x = self.conv_block5(x)
        # print(f"Output shape after Conv 5 Block {x.shape}")
        x = self.avgpool(x)
        # print(f"Output shape after Avg Pool Block {x.shape}")
        x = self.fc1(x)
        # print(f"Output shape after Fully Connected Layer 1 Block {x.shape}")
        x = self.fc2(x)
        # print(f"Output shape after Fully Connected Layer 2 Block {x.shape}")
        x = self.classifier(x)
        # print(f"Output shape after Classifier Block {x.shape}")

        return x
