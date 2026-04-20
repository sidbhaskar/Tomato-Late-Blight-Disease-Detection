import os
import torch
import json
import io
import uuid
import cv2
import numpy as np
from datetime import datetime
from PIL import Image
from torchvision import models, transforms
from collections import Counter

# --- Configuration ---
CLASS_NAMES = [ "Diseased","Healthy", "Weed"]
INPUT_FOLDER = r"C:\Users\white\Downloads\New folder" 
MODEL_PATH = r"E:\Coding\My Work\Multiclass FL\New folder\client1_model.pt"
DISEASE_THRESHOLD = 50.0  # Trigger alert if > 50% of plants are diseased

def get_inference_model(model_path):
    # Initialize the architecture
    model = models.resnet18(weights=None) # Updated 'pretrained' to 'weights' per warning
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, len(CLASS_NAMES))
    
    # Load the state dict
    state_dict = torch.load(model_path, map_location=torch.device('cpu'))
    
    # Create a new state dict without the "model." prefix
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('model.'):
            new_state_dict[k[6:]] = v  # Remove 'model.' (6 characters)
        else:
            new_state_dict[k] = v
            
    # Load the corrected state dict
    model.load_state_dict(new_state_dict)
    model.eval()
    return model

def preprocess_image(image_bytes):
    # 1. Convert bytes to OpenCV format
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # 2. Convert to HSV to detect "Green"
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Define range of green color (Adjust these if your plants are very pale/dark)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    
    # Threshold the HSV image to get only green colors
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # 3. Find the largest green object (the plant)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Get the largest contour by area
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Add some padding to the crop so we see the whole leaf
        padding = 50
        y_start = max(0, y - padding)
        y_end = min(img.shape[0], y + h + padding)
        x_start = max(0, x - padding)
        x_end = min(img.shape[1], x + w + padding)
        
        # Crop the original image
        img = img[y_start:y_end, x_start:x_end]

    # 4. Convert back to PIL for Torchvision transforms
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(img_rgb)

    # 5. Apply your existing Torchvision transforms
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    return transform(image_pil).unsqueeze(0)

def process_folder(folder_path, model_path):
    model = get_inference_model(model_path)
    all_results = []
    summary_counts = Counter({ "Diseased": 0, "Healthy": 0, "Weed": 0})
    
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_extensions)]
    
    if not files:
        print("No images found in the folder.")
        return

    print(f"Scanning {len(files)} images...")
    
    for filename in files:
        file_path = os.path.join(folder_path, filename)
        try:
            with open(file_path, 'rb') as f:
                img_bytes = f.read()
            
            tensor = preprocess_image(img_bytes)
            with torch.no_grad():
                outputs = model(tensor)
                probs = torch.nn.functional.softmax(outputs[0], dim=0)
                conf, index = torch.max(probs, 0)
            
            prediction = CLASS_NAMES[index.item()]
            summary_counts[prediction] += 1
            
            all_results.append({
                "metadata": {"image_id": str(uuid.uuid4()), "filename": filename},
                "prediction": prediction,
                "confidence": round(conf.item() * 100, 2)
            })
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    # --- ALERT LOGIC ---
    total = len(all_results)
    disease_pct = (summary_counts["Diseased"] / total) * 100 if total > 0 else 0
    
    alert_triggered = disease_pct > DISEASE_THRESHOLD
    alert_message = f"CRITICAL: Disease detected in {disease_pct:.1f}% of crop!" if alert_triggered else "Status: Normal"

    # Final JSON Structure
    final_output = {
        "batch_metadata": {
            "total_images": total,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        },
        "summary": dict(summary_counts),
        "alerts": {
            "disease_alert": alert_triggered,
            "disease_percentage": round(disease_pct, 2),
            "threshold_limit": DISEASE_THRESHOLD,
            "message": alert_message
        },
        "detailed_results": all_results
    }

    with open('batch_results_with_alerts.json', 'w') as f:
        json.dump(final_output, f, indent=4)
    
    print(f"\n--- Process Complete ---")
    print(f"Alert Status: {alert_message}")

    return final_output

if __name__ == "__main__":
    if os.path.exists(INPUT_FOLDER):
        process_folder(INPUT_FOLDER, MODEL_PATH)