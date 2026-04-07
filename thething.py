import cv2 as cv
import torch
import torch.nn.functional as F
from torchvision import transforms
from facenet_pytorch import MTCNN
from PIL import Image

# Make sure you are importing the UPDATED architecture
from train import DeepfakeDetector 

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def analyze_video(video_path, model_path='deepfake_model.pth'):
    model = DeepfakeDetector().to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    mtcnn = MTCNN(image_size=128, margin=20, keep_all=False, device=device)
    
    capture = cv.VideoCapture(video_path)
    predictions_fake = [] # We will store the probability of it being 'fake'
    frame_count = 0
    
    print(f"Analyzing {video_path}...")
    
    while True:
        isTrue, frame = capture.read()
        if not isTrue: break
            
        if frame_count % 15 == 0:
            frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            img_pil = Image.fromarray(frame_rgb)
            
            face_tensor = mtcnn(img_pil)
            
            if face_tensor is not None:
                face_tensor = (face_tensor + 1) / 2 
                face_tensor = face_tensor.unsqueeze(0).to(device)
                
                with torch.no_grad():
                    # The model outputs raw logits: [score_fake, score_real]
                    logits = model(face_tensor)
                    
                    # Convert raw scores to probabilities [prob_fake, prob_real]
                    probabilities = F.softmax(logits, dim=1)
                    
                    # Grab the probability for class 0 (Fake)
                    prob_fake = probabilities[0][0].item() 
                    predictions_fake.append(prob_fake)
                    
        frame_count += 1
        
    capture.release()
    
    if len(predictions_fake) == 0:
        return "Could not find any clear faces in the video."
        
    avg_fake_prob = sum(predictions_fake) / len(predictions_fake)
    
    # If the average probability of being fake is over 50%
    label = "FAKE" if avg_fake_prob > 0.5 else "REAL"
    
    print(f"\n--- RESULTS ---")
    print(f"Frames analyzed: {len(predictions_fake)}")
    print(f"Fake Probability: {avg_fake_prob*100:.2f}%")
    print(f"Verdict: {label}")

if __name__ == '__main__':
    # Test it on a video
     analyze_video(r'data/test/221a32a207b6425c8c36010696b427ba.mp4')
