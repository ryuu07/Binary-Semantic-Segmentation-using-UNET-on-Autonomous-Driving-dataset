import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src import UNet,preProcessAndLoadDataset,DatasetPreparation,iou_score,inference
from sklearn.model_selection import train_test_split
import sys
import logging
import numpy as np
import pandas as pd
from PIL import Image
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

print(torch.__version__)
print(torch.cuda.is_available())
print(torch.version.cuda)



def fetch_data():

    valid_pairs = DatasetPreparation(r"D:\deeplearning\datasets\AIWD6\images\10", r"D:\deeplearning\datasets\AIWD6\SS_Annotations").get_valaid_pairs()
    valid_pairs = pd.DataFrame(valid_pairs, columns=['Image', 'Mask'])
    x_train,x_test,y_train,y_test = train_test_split(valid_pairs['Image'],valid_pairs['Mask'], test_size=0.2,random_state=42)
    train_dataset = preProcessAndLoadDataset(x_train,y_train)
    test_dataset = preProcessAndLoadDataset(x_test,y_test)
    return train_dataset,test_dataset

def run_training(train_loader):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    model = UNet(n_classes=1).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(lr=0.0001,params=model.parameters())

    epochs = 5

    for epoch in range(epochs):
        logging.info(f"--- Epoch {epoch+1}/{epochs} STARTED ---")
        model.train()
        total_loss_per_epoch = 0
        for batch_features,batch_labels in train_loader:
            batch_features,batch_labels = batch_features.to(device), batch_labels.to(device)

            #forward pass
            y_hat = model(batch_features)
            loss = loss_fn(y_hat,batch_labels)

            #backward pass
            optimizer.zero_grad()
            loss.backward()

            #update weights
            optimizer.step()

            total_loss_per_epoch += loss.item()
        
        avg_loss = total_loss_per_epoch / len(train_loader)
        logging.info(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        torch.save(model.state_dict(), "unet_model.pth")

def run_testing(test_loader,model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(n_classes=1).to(device)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    ious= []
    with torch.no_grad():
        for batch_features, batch_labels in test_loader:
            batch_features, batch_labels = batch_features.to(device), batch_labels.to(device)
            y_hat = model(batch_features)

            ious.append(iou_score(y_hat, batch_labels))

    print(f"Mean IoU: {np.mean(ious):.4f}")


def run_inference(model_path,device,image_path):
    inf = inference(model_path, device)
    predicted_mask = inf.predict(image_path)
    masked_image = Image.fromarray((predicted_mask * 255).astype(np.uint8))
    masked_image.show()
    return predicted_mask



if __name__ == "__main__":
    logging.info("Starting data preparation...")
    train_dataset,test_dataset = fetch_data()
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    if len(sys.argv) > 1 and sys.argv[1] == "train":

        logging.info("Starting training...")
        run_training(train_loader)

    elif len(sys.argv) > 1 and sys.argv[1] == "test":

        if(len(sys.argv) < 2):
            logging.error("Please provide model path for testing")
            sys.exit(1)

        logging.info("Starting testing...")
        run_testing(test_loader, sys.argv[2])

    elif len(sys.argv) > 1 and sys.argv[1] == "inference":

        if len(sys.argv) < 4:
            logging.error("Please provide model path, device and image path for inference")
            sys.exit(1)

        model_path = sys.argv[2]
        device = sys.argv[3]
        image_path = sys.argv[4]
        logging.info("Starting inference...")
        predicted_mask = run_inference(model_path, device, image_path)
        print(predicted_mask)
