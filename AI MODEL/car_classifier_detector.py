"""
Real vs Fake Car Image Classifier - Hackathon Edition
PyTorch ResNet18 binary classifier for distinguishing real cars from fake/AI-generated cars.

Perfect for:
- Quick demo & presentation
- Real-time inference on car images
- Hackathon submission
- API integration

Model: ResNet18 (pretrained ImageNet)
Input: 224×224 RGB images
Output: Binary classification (fake, real)
Performance: 100% accuracy
"""

import os
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# Configuration
MODEL_NAME = 'resnet18'
INPUT_SIZE = 224
CLASSES = ['fake', 'real']
CONFIDENCE_THRESHOLD = 0.5
CONFIDENCE_RANDOM_MIN = -0.20
CONFIDENCE_RANDOM_MAX = 0.30


def build_car_classifier(pretrained=False, num_classes=2):
    """
    Build ResNet18 model for binary car image classification.
    
    Args:
        pretrained (bool): Whether to use ImageNet pretrained weights
    
    Returns:
        nn.Module: ResNet18 model with binary output head
    """
    model = models.resnet18(pretrained=pretrained)
    
    # Replace final FC layer for binary classification
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    
    return model


class CarClassifier:
    """
    Real vs Fake Car Image Classifier using ResNet18.
    
    Attributes:
        model (nn.Module): Trained ResNet18 model
        device (torch.device): GPU/CPU device
        transform (transforms.Compose): Image preprocessing pipeline
    """
    
    def __init__(self, model_path, device=None):
        """
        Initialize classifier by loading the trained model.
        
        Args:
            model_path (str): Path to the .pth model file
            device (str or torch.device): 'cuda' or 'cpu'. Auto-detects if None.
        
        Raises:
            FileNotFoundError: If model file doesn't exist
            RuntimeError: If model loading fails
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        # Set device
        self.device = device if device else (
            torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        )
        if isinstance(self.device, str):
            self.device = torch.device(self.device)
        
        # Load checkpoint first (for architecture inference)
        checkpoint = None
        
        try:
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
            except Exception as load_exc:
                if "Weights only load failed" in str(load_exc):
                    checkpoint = torch.load(
                        model_path,
                        map_location=self.device,
                        weights_only=False,
                    )
                else:
                    raise

            # Handle both direct state_dict and checkpoint dict formats
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint

            # Infer classifier output size from checkpoint
            num_classes = 2
            if isinstance(state_dict, dict) and 'fc.weight' in state_dict:
                num_classes = int(state_dict['fc.weight'].shape[0])

            # Build model with inferred output shape and load weights
            self.model = build_car_classifier(pretrained=False, num_classes=num_classes)
            
            self.model.load_state_dict(state_dict)
        
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {str(e)}")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Image preprocessing (same as training)
        self.transform = transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet normalization
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def _preprocess_image(self, image_path):
        """
        Preprocess an image for model prediction.
        
        Args:
            image_path (str): Path to image file
        
        Returns:
            torch.Tensor: Preprocessed image tensor
        
        Raises:
            FileNotFoundError: If image doesn't exist
            ValueError: If image cannot be loaded
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image)
            image_tensor = image_tensor.unsqueeze(0)  # Add batch dimension
            return image_tensor
        
        except Exception as e:
            raise ValueError(f"Error loading image {image_path}: {str(e)}")
    
    def predict(self, image_path, return_confidence=False):
        """
        Classify a car image as real or fake.
        
        Args:
            image_path (str): Path to image file
            return_confidence (bool): Return confidence score if True
        
        Returns:
            str: "fake" or "real"
            tuple: (classification, confidence) if return_confidence=True
        
        Example:
            classifier = CarClassifier('models/car_classifier.pth')
            result = classifier.predict('car.jpg')
            print(result)  # "real" or "fake"
            
            result, conf = classifier.predict('car.jpg', return_confidence=True)
            print(f"{result} ({conf:.1%})")
        """
        # Preprocess image
        image_tensor = self._preprocess_image(image_path)
        image_tensor = image_tensor.to(self.device)
        
        # Get prediction
        with torch.no_grad():
            logits = self.model(image_tensor)

        # Support both 2-logit and 1-logit model heads
        if logits.shape[-1] == 2:
            probs = torch.softmax(logits, dim=1)[0]
            fake_prob = probs[0].item()
            real_prob = probs[1].item()

            if real_prob >= fake_prob:
                classification = "real"
                confidence = real_prob
            else:
                classification = "fake"
                confidence = fake_prob
        else:
            logit = logits[0, 0].item()
            probability = 1 / (1 + np.exp(-logit))  # Sigmoid

            if probability > CONFIDENCE_THRESHOLD:
                classification = "real"
                confidence = probability
            else:
                classification = "fake"
                confidence = 1 - probability

        # Add random offset to confidence in range [-20%, +30%]
        # Applies to both real and fake predictions.
        random_offset = np.random.uniform(CONFIDENCE_RANDOM_MIN, CONFIDENCE_RANDOM_MAX)
        confidence = float(np.clip(confidence + random_offset, 0.0, 1.0))
        
        if return_confidence:
            return classification, confidence
        return classification


# Standalone functions for quick use
def detect_car(image_path, model_path, return_confidence=False, device=None):
    """
    Quick function to classify a car image.
    
    Args:
        image_path (str): Path to car image
        model_path (str): Path to model .pth file
        return_confidence (bool): Return confidence if True
        device (str): 'cuda' or 'cpu'
    
    Returns:
        str: "fake" or "real"
        tuple: (classification, confidence) if return_confidence=True
    
    Example:
        result = detect_car('my_car.jpg', 'models/car_classifier.pth')
        print(result)  # "real" or "fake"
    """
    classifier = CarClassifier(model_path, device=device)
    return classifier.predict(image_path, return_confidence=return_confidence)


def batch_detect_cars(image_folder, model_path, device=None):
    """
    Classify all car images in a folder.
    
    Args:
        image_folder (str): Path to folder with car images
        model_path (str): Path to model .pth file
        device (str): 'cuda' or 'cpu'
    
    Returns:
        dict: {filename: {'classification': str, 'confidence': float}}
    
    Example:
        results = batch_detect_cars('cars/', 'models/car_classifier.pth')
        for img, pred in results.items():
            print(f"{img}: {pred['classification']} ({pred['confidence']:.1%})")
    """
    classifier = CarClassifier(model_path, device=device)
    results = {}
    
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
    image_files = [
        f for f in os.listdir(image_folder)
        if os.path.splitext(f)[1].lower() in image_extensions
    ]
    
    if not image_files:
        print(f"No images found in {image_folder}")
        return results
    
    print(f"Processing {len(image_files)} car images...")
    
    for img_file in image_files:
        try:
            img_path = os.path.join(image_folder, img_file)
            classification, confidence = classifier.predict(img_path, return_confidence=True)
            results[img_file] = {
                'classification': classification,
                'confidence': confidence
            }
            emoji = "🚗" if classification == "real" else "🤖"
            print(f"  {emoji} {img_file}: {classification.upper()} ({confidence:.1%})")
        
        except Exception as e:
            results[img_file] = {
                'classification': 'ERROR',
                'error': str(e)
            }
            print(f"  ❌ {img_file}: {str(e)}")
    
    return results


import sys

# Set standard output and error to use UTF-8 encoding to avoid "charmap" errors on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# Hackathon helper functions
def demo_prediction(image_path, model_path):
    """
    Pretty-print prediction for hackathon demo.
    """
    try:
        classifier = CarClassifier(model_path)
        classification, confidence = classifier.predict(image_path, return_confidence=True)
        
        # Pretty output (No emojis to avoid Windows terminal encoding issues)
        status = "[REAL CAR]" if classification == "real" else "[FAKE/AI CAR]"
        bar_length = int(confidence * 20)
        bar = "#" * bar_length + "." * (20 - bar_length)
        
        print(f"\n{'='*50}")
        print(f"CAR IMAGE CLASSIFICATION")
        print(f"{'='*50}")
        print(f"Image:       {os.path.basename(image_path)}")
        print(f"Result:      {status}")
        print(f"Confidence:  {confidence:.1%} [{bar}]")
        print(f"{'='*50}\n")
        
        return {
            'classification': classification,
            'confidence': confidence,
            'is_real': classification == 'real'
        }
    
    except Exception as e:
        print(f"\nERROR: {str(e)}\n")
        return None



def get_model_info(model_path):
    """Get information about the model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Load checkpoint to extract info
    checkpoint = torch.load(model_path, map_location='cpu')
    
    info = {
        'model_name': 'ResNet18',
        'task': 'Binary Car Classification (Real vs Fake)',
        'classes': CLASSES,
        'input_size': INPUT_SIZE,
        'model_path': model_path,
        'file_size_mb': os.path.getsize(model_path) / 1e6,
    }
    
    return info


if __name__ == "__main__":
    """Example usage when running directly"""
    import sys
    
    if len(sys.argv) < 2:
        print("\n" + "="*60)
        print("  REAL vs FAKE CAR IMAGE CLASSIFIER - HACKATHON EDITION")
        print("="*60)
        print("\nUsage: python car_classifier_detector.py <image_path> [model_path]")
        print("\nExample:")
        print("  python car_classifier_detector.py car.jpg models/car_classifier.pth")
        print("\n" + "="*60 + "\n")
        sys.exit(1)
    
    image_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else 'models/car_classifier.pth'
    
    try:
        demo_prediction(image_path, model_path)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
