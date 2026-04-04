from ..data import *
from ..unet import UNet
from torchvision import transforms
import torch
from PIL import Image

__all__ = ["inference"]

class inference():
    def __init__(self,model_path,device):
        super().__init__()
        self.device = device
        self.model = UNet(n_classes=1).to(self.device)
        self.model.load_state_dict(torch.load(model_path, weights_only=True))
        self.model.eval()
        
    def predict(self,image_path):
        img = Image.open(image_path)
        preprocess = transforms.Compose([
            transforms.Resize((128,128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        img = preprocess(img).unsqueeze(0).to(self.device) # Add batch_size dimension = 1 and move to device

        with torch.no_grad():
            y_hat = self.model(img)
            predicted_mask = (torch.sigmoid(y_hat) > 0.5).float() # Apply sigmoid and threshold at 0.5

        return predicted_mask.squeeze().cpu().numpy() # Remove batch_size dimension and return array with shape (1, 128, 128) for binary mask