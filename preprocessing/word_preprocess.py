import cv2
import os
from tqdm import tqdm

def preprocess_word_image(image_path, target_height=28, use_binarization=True):
    """Preprocess word images: grayscale + binarization"""
    try:
        # Read as grayscale
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return None
        
        # Apply binarization (Otsu's method)
        if use_binarization:
            _, image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return image
    except Exception as e:
        print(f"Error: {image_path}: {e}")
        return None

if __name__ == "__main__":
    base_word_dir = "word"
    save_word_dir = "processed_word_dataset"
    os.makedirs(save_word_dir, exist_ok=True)
    
    print("Scanning for images in word folder...")
    image_files = []
    for root, dirs, files in os.walk(base_word_dir):
        for file in files:
            if file.endswith('.png'):
                image_files.append(os.path.join(root, file))
    
    print(f"Found {len(image_files)} images to process\n")
    
    processed_count = 0
    for image_path in tqdm(image_files):
        processed = preprocess_word_image(image_path)
        if processed is not None:
            # Get relative path from base_word_dir to maintain folder structure
            relative_path = os.path.relpath(image_path, base_word_dir)
            save_path = os.path.join(save_word_dir, relative_path)
            
            # Create subdirectories if they don't exist
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            cv2.imwrite(save_path, processed)
            processed_count += 1
    
    print(f"\nDone! Processed {processed_count}/{len(image_files)} images")