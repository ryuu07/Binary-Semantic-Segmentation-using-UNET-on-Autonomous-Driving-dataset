import torchvision.transforms.functional as TF
from torchvision import transforms
from torch.utils.data import Dataset,DataLoader
import random
from PIL import Image

class preProcessAndLoadDataset(Dataset):
    def __init__(self,x_train,y_train):
        super().__init__()
        self.x = x_train
        self.y = y_train
        self.Preprocess = transforms.Compose([
            transforms.Resize((128,128)),
            transforms.ToTensor(),
        ])
    def __len__(self):
        return len(self.x)
    def __getitem__(self, idx):

        img = Image.open(self.x.iloc[idx])
        mask = Image.open(self.y.iloc[idx])

        if random.random() > 0.5:
            img = TF.hflip(img)
            mask = TF.hflip(mask)

        img = self.Preprocess(img)
        img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        mask = self.Preprocess(mask)

        return img, mask