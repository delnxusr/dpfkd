# <!-- using the same script written previously, you have to extract frames, from those frames you have to do MTCNN face extraction, and then pass it to your cnn for deepfake detection. 3 step process. Supervised learning. Implement a very simple cnn pipeline to check for deepfake. The biggest giveaway is the person or the face. enhances prob of getting it right.
# Read abt MTCNN face extraction. -->
import cv2 as cv
import os
import glob
import torch
from facenet_pytorch import MTCNN
from PIL import Image
import torch.nn as nn


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# MTCNN will automatically crop and resize to 128x128
mtcnn = MTCNN(image_size=128, margin=20, keep_all=False, device=device)

def extract_and_crop(video_folder, output_folder, label):
    os.makedirs(output_folder, exist_ok=True)
    video_files = glob.glob(os.path.join(video_folder, '*.mp4'))
    
    print(f"Processing {len(video_files)} {label} videos...")

    for video_path in video_files:
        capture = cv.VideoCapture(video_path)
        video_name = os.path.basename(video_path).split('.')[0]
        
        noframe = int(capture.get(cv.CAP_PROP_FRAME_COUNT))
        if noframe < 10:
            capture.release()
            continue
            
        fr = noframe // 10 # Extract ~10 frames per video
        N = 0
        
        while True:
            isTrue, frame = capture.read()
            if not isTrue:
                break 
                
            if N % fr == 0:
                # Convert BGR (OpenCV) to RGB (MTCNN/PIL)
                frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                img_pil = Image.fromarray(frame_rgb)
                
                # Save path for the face
                save_path = os.path.join(output_folder, f'{video_name}_frame{N}.jpg')
                
                # MTCNN detects the face and saves it directly to the path
                mtcnn(img_pil, save_path=save_path)
                
            N += 1
        capture.release()

if __name__ == '__main__':
    print(f"Using device: {device}")
    extract_and_crop(r'C:\Users\rishe\OneDrive\Desktop\pf\data\train\real', 'dataset_faces/real', 'REAL')
    extract_and_crop(r'C:\Users\rishe\OneDrive\Desktop\pf\data\train\fake', 'dataset_faces/fake', 'FAKE')
    print("Preprocessing complete!")


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class DeepfakeDetector(nn.Module):
    def __init__(self):
        super(DeepfakeDetector, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            # CHANGED: Output is now 2 classes (Real and Fake)
            nn.Linear(512, 2) 
            # REMOVED Sigmoid. CrossEntropyLoss expects raw, un-activated numbers (logits)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

