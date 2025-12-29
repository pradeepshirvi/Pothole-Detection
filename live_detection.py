import cv2
import torch
import numpy as np
from pathlib import Path
import time
from datetime import datetime
from ultralytics import YOLO

class LivePotholeDetector:
    def __init__(self, model_path=None):
        # Force CPU since GT 730 is not CUDA-supported
        self.device = "cpu"
        
        if model_path is None:
            # Find the latest trained model
            model_dir = Path("models/trained_models")
            model_files = list(model_dir.glob("**/weights/best.pt"))
            if not model_files:
                print("❌ No trained model found. Please train first.")
                exit()
            model_path = model_files[0]
        
        print(f"Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.model.to(self.device)
        print(f"✅ Model loaded on CPU")

    def detect(self, frame, conf_threshold=0.25):
        # Convert BGR (OpenCV) to RGB (YOLO expects RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.model.predict(rgb_frame, conf=conf_threshold, verbose=False, device=self.device)

        detections = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                detections.append({
                    'bbox': box.xyxy[0].cpu().numpy().astype(int),
                    'confidence': float(box.conf[0]),
                    'class': 'pothole'
                })

        if detections:
            print(f"Detections: {detections}")
        return detections


    def draw_detections(self, frame, detections):
        """Draw detections on frame"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            
            # Color based on confidence
            if conf > 0.7:
                color = (0, 0, 255)  # Red
            elif conf > 0.4:
                color = (0, 165, 255)  # Orange
            else:
                color = (0, 255, 0)  # Green
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"pothole {conf:.2f}"
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame

    def run_webcam(self):
        """Run live detection"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Cannot open webcam")
            return
        
        print("🎥 Live detection started! Press 'q' to quit, 's' to save screenshot, +/- to adjust confidence")
        
        conf_threshold = 0.25
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize frame for faster processing
            frame = cv2.resize(frame, (640, 480))
            
            # Detect potholes
            detections = self.detect(frame, conf_threshold)
            
            # Draw detections
            processed_frame = self.draw_detections(frame.copy(), detections)
            
            # Calculate FPS
            frame_count += 1
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0
            
            # Display info
            info_text = [
                f"FPS: {fps:.1f}",
                f"Detections: {len(detections)}",
                f"Conf: {conf_threshold:.2f}",
                f"Device: CPU"
            ]
            
            for i, text in enumerate(info_text):
                cv2.putText(processed_frame, text, (10, 30 + i*25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow('Pothole Detection', processed_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.save_screenshot(frame, detections)
            elif key == ord('+'):
                conf_threshold = min(conf_threshold + 0.05, 0.95)
                print(f"Confidence: {conf_threshold:.2f}")
            elif key == ord('-'):
                conf_threshold = max(conf_threshold - 0.05, 0.05)
                print(f"Confidence: {conf_threshold:.2f}")
        
        cap.release()
        cv2.destroyAllWindows()

    def save_screenshot(self, frame, detections):
        """Save current frame with detections"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"detection_{timestamp}.jpg"
        
        result_frame = self.draw_detections(frame.copy(), detections)
        cv2.imwrite(filename, result_frame)
        
        print(f"💾 Screenshot saved: {filename}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run live pothole detection')
    parser.add_argument('--model', type=str, help='Path to model weights')
    
    args = parser.parse_args()
    
    detector = LivePotholeDetector(args.model)
    detector.run_webcam()
