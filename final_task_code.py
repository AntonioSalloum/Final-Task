import torch
from torch.utils.data import Dataset, DataLoader
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import albumentations as A

class MyDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.images = os.listdir(root_dir)
        self.transform = transform

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, index):
        image_path = os.path.join(self.root_dir, self.images[index])
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image=image)["image"]
        return image


def visualize_four_images():
    root_image_dir_path = "C:/Users/User/Desktop/Final_task/dataset/data/images"
    ctr = 0
    for imagename in os.listdir(root_image_dir_path):
        image_path = os.path.join(root_image_dir_path, imagename)
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        cv2.imshow("Image From Dataset", image)
        cv2.waitKey(0)
        ctr += 1
        if(ctr == 4):
            break


image_path = "C:/Users/User/Desktop/Final_task/dataset/images/train/0.png"
image = cv2.imread(image_path)

def visualize_one_image(image): 
    cv2.imshow("ImageWindow", image)
    cv2.waitKey(0)

transform = A.Compose(
    [
        A.HorizontalFlip(p=0.3),
        A.RandomRotate90(p=0.7),
        A.CLAHE(p=0.5),
        A.Transpose(p=0.3),
        A.Blur(blur_limit=3, p=0.2),
        A.OpticalDistortion(p=0.4),
        A.GridDistortion(p=0.4),
        A.VerticalFlip(p=0.2),
        A.ToGray(p=0.01),
        A.ChannelShuffle(p=0.7),
        A.MedianBlur(blur_limit=3, p=0.3),
    ],strict=True, seed=123
)

augmented_image = transform(image=image)["image"]
# visualize_one_image(augmented_image)

dataset = MyDataset("C:/Users/User/Desktop/Final_task/dataset/images/train")

train_dataset, validation_dataset = train_test_split(dataset, test_size=0.2, random_state=42)

train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=2)
test_dataloader = DataLoader(validation_dataset, batch_size=16, shuffle=False, num_workers=2)

model = torch.hub.load('ultralytics/yolov5', 'custom', path='C:/Users/User/Desktop/Final_task/yolov5/runs/train/exp3/weights/best.pt')

im = "C:/Users/User/Desktop/Final_task/dataset/images/combined_dataset/augmented_171.png"
results = model(im)  
results.save()
results.show()


