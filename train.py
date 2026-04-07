import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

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
            nn.Dropout(0.3),
            # CHANGED: Output is now 2 classes (Real and Fake)
            nn.Linear(512, 2) 
            # REMOVED Sigmoid. CrossEntropyLoss expects raw, un-activated numbers (logits)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

if __name__ == '__main__':
    transform = transforms.Compose([transforms.ToTensor()])
    
    # PyTorch automatically assigns labels alphabetically!
    # If your folders are 'dataset_faces/fake' and 'dataset_faces/real':
    # 'fake' = Class 0
    # 'real' = Class 1
    dataset = datasets.ImageFolder(root='dataset_faces', transform=transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = DeepfakeDetector().to(device)
    
    # CHANGED: Now using CrossEntropyLoss
    criterion = nn.CrossEntropyLoss() 
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 10
    print("Starting Training with CrossEntropyLoss...")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            # CHANGED: CrossEntropy expects a 1D tensor of integers (long). 
            # No need to unsqueeze or make them floats anymore!
            labels = labels.to(device).long() 

            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} - Loss: {running_loss/len(dataloader):.4f}")

    torch.save(model.state_dict(), 'deepfake_model.pth')
    print("Model saved as deepfake_model.pth")