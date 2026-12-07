import cv2
import os
from tqdm import tqdm

def preprocess_char_image(image_path, target_size=64, use_binarization=True):
    """Preprocess character images: grayscale + binarization + resize to 64x64"""
    try:
        # Read as grayscale
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return None
        
        # Apply binarization (Otsu's method)
        if use_binarization:
            _, image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Resize to target size (64x64 to match word height)
        image = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_AREA)
        
        return image
    except Exception as e:
        print(f"Error: {image_path}: {e}")
        return None

if __name__ == "__main__":
    base_char_dir = "dataset"
    save_char_dir = "processed_char_dataset"
    os.makedirs(save_char_dir, exist_ok=True)
    
    print("Scanning for images in dataset folder...")
    image_files = []
    for root, dirs, files in os.walk(base_char_dir):
        for file in files:
            if file.endswith(('.png', '.jpg', '.jpeg')):
                image_files.append(os.path.join(root, file))
    
    print(f"Found {len(image_files)} images to process\n")
    
    processed_count = 0
    for image_path in tqdm(image_files):
        processed = preprocess_char_image(image_path)
        if processed is not None:
            # Get relative path from base_char_dir to maintain folder structure
            relative_path = os.path.relpath(image_path, base_char_dir)
            save_path = os.path.join(save_char_dir, relative_path)
            
            # Create subdirectories if they don't exist
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            cv2.imwrite(save_path, processed)
            processed_count += 1
    
    print(f"\nDone! Processed {processed_count}/{len(image_files)} images")
