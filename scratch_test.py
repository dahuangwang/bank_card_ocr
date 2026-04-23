import sys
import os
import cv2
import time
from image_utils import DBNetDetector

def test_model(model_name, model_path, test_image_path):
    print(f"\nEvaluating: {model_name}")
    print("-" * 40)
    
    # Init detector
    detector = DBNetDetector(
        model_path=model_path,
        binary_thresh=0.3, # using the default values
        box_thresh=0.5,
        unclip_ratio=1.5
    )
    
    # Load image
    img = cv2.imread(test_image_path)
    if img is None:
        print(f"Error loading image: {test_image_path}")
        return
        
    start_time = time.time()
    cropped, bbox, annotated = detector.detect_card_number_region(img)
    duration = time.time() - start_time
    
    print(f"Inference Time: {duration:.4f} seconds")
    
    if bbox is not None:
        print(f"Detected Box: {bbox} (x, y, w, h)")
        print(f"Aspect Ratio: {bbox[2] / bbox[3]:.2f}")
        # Save output image
        out_name = f"result_{model_name}.jpg"
        cv2.imwrite(out_name, annotated)
        print(f"Saved annotated image to {out_name}")
        
        # Save crop
        cv2.imwrite(f"crop_{model_name}.jpg", cropped)
    else:
        print("NO BOX DETECTED")

def main():
    img_path = r"f:\My_project\bank\bank1\JPEGImages\16.jpg"
    print(f"Testing on image: {img_path}")
    
    test_model("lightweight", "dbnet_default.onnx", img_path)
    test_model("standard", "dbnet_standard.onnx", img_path)

if __name__ == "__main__":
    main()
