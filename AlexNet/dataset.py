
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
import os

class ImagenetteCSVDataset(Dataset):
    def __init__(self, csv_path, root_dir, label_column="noisy_labels_0", is_train=True, transform=None):

        df = pd.read_csv(csv_path)

        # Filter based on 'is_valid' column
        if is_train:
            self.data = df[df['is_valid'] == False].reset_index(drop=True)
        else:
            self.data = df[df['is_valid'] == True].reset_index(drop=True)


        self.root_dir = root_dir
        self.transform = transform
        self.label_column = label_column

        # Use clean labels to establish the 10 class Names
        self.classes = sorted(df["noisy_labels_0"].unique())
        self.classes_to_index = {class_name: i for i, class_name in enumerate(self.classes)}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img_relative_path = self.data.iloc[index]['path']
        img_path = os.path.join(self.root_dir, img_relative_path)

        image = Image.open(img_path).convert('RGB')
        label_name = self.data.iloc[index][self.label_column]
        label = self.classes_to_index[label_name]

        if self.transform:
            image = self.transform(image)

        return image, label


