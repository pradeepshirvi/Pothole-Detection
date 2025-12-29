from ultralytics import YOLO
from pathlib import Path
import torch

class ModelValidator:
    def __init__(self):
        self.data_dir = Path(r"D:\Pothole Detection\yolo_data")
        self.model_dir = Path("models/trained_models")
        self.device = "0" if torch.cuda.is_available() else "cpu"
    
    def validate_model(self, model_path=None):
        """Validate a trained model"""
        if model_path is None:
            # Find the latest model
            model_files = list(self.model_dir.glob("**/weights/best.pt"))
            if not model_files:
                print("❌ No trained model found. Please train first.")
                return None
            
            model_path = model_files[0]
            print(f"Using model: {model_path}")
        
        # Load model
        model = YOLO(model_path)
        
        print("📊 Evaluating model performance...")
        results = model.val(
            data=str(self.data_dir / "data.yaml"),
            split="val",
            conf=0.001,
            iou=0.6,
            device=self.device
        )
        
        # Display results
        print("\n" + "="*50)
        print("🎯 MODEL PERFORMANCE REPORT")
        print("="*50)
        
        if hasattr(results, 'box'):
            print(f"mAP50: {results.box.map50:.3%}")
            print(f"mAP50-95: {results.box.map:.3%}")
            print(f"Precision: {results.box.mp:.3%}")
            print(f"Recall: {results.box.mr:.3%}")
            
            # Performance assessment
            if results.box.map50 >= 0.85:
                print("✅ EXCELLENT: High accuracy achieved!")
            elif results.box.map50 >= 0.7:
                print("✅ GOOD: Reasonable accuracy")
            elif results.box.map50 >= 0.5:
                print("⚠️  FAIR: Needs improvement")
            else:
                print("❌ POOR: Model needs more training/data")
                
        return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Validate YOLOv8 model')
    parser.add_argument('--model', type=str, help='Path to model weights')
    
    args = parser.parse_args()
    
    validator = ModelValidator()
    validator.validate_model(args.model)