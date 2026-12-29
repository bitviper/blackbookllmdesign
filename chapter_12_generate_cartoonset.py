import numpy as np
import os
import cv2

# Set parameters
NUM_IMAGES = 10000
IMG_SIZE = 64
OUT_DIR = "cartoonset_data"
CSV_PATH = "cartoonset_attributes.csv"

if not os.path.exists(OUT_DIR):
    os.makedirs(OUT_DIR)

def generate_face(idx):
    # Create blank white canvas
    img = np.ones((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8) * 255
    
    # 1. Base Face
    skin_colors = [(224, 255, 255), (192, 224, 255), (144, 208, 255), (96, 160, 255)] # BGR format
    skin_color = skin_colors[np.random.randint(len(skin_colors))]
    center = (IMG_SIZE // 2, IMG_SIZE // 2)
    radius = 20
    cv2.circle(img, center, radius, skin_color, -1)
    
    # 2. Eyes
    eye_color = (0, 0, 0)
    left_eye = (center[0] - 8, center[1] - 4)
    right_eye = (center[0] + 8, center[1] - 4)
    cv2.circle(img, left_eye, 2, eye_color, -1)
    cv2.circle(img, right_eye, 2, eye_color, -1)
    
    # 3. Mouth
    mouth_y = center[1] + 8
    cv2.ellipse(img, (center[0], mouth_y), (6, 3), 0, 0, 180, (0, 0, 255), -1)
    
    # Attributes
    has_glasses = np.random.rand() > 0.5
    has_beard = np.random.rand() > 0.5
    
    # 4. Glasses
    if has_glasses:
        glasses_color = (0, 0, 0) # Black glasses
        # Left lens
        cv2.rectangle(img, (left_eye[0] - 6, left_eye[1] - 5), (left_eye[0] + 6, left_eye[1] + 5), glasses_color, 2)
        # Right lens
        cv2.rectangle(img, (right_eye[0] - 6, right_eye[1] - 5), (right_eye[0] + 6, right_eye[1] + 5), glasses_color, 2)
        # Bridge
        cv2.line(img, (left_eye[0] + 6, left_eye[1]), (right_eye[0] - 6, right_eye[1]), glasses_color, 2)
        # Arms
        cv2.line(img, (left_eye[0] - 6, left_eye[1]), (center[0] - 18, center[1] - 8), glasses_color, 2)
        cv2.line(img, (right_eye[0] + 6, right_eye[1]), (center[0] + 18, center[1] - 8), glasses_color, 2)
        
    # 5. Beard
    if has_beard:
        beard_color = [(0, 0, 0), (0, 50, 100), (50, 50, 50)] # Different beard shades
        color = beard_color[np.random.randint(len(beard_color))]
        # Draw a polygon for the beard
        pts = np.array([
            [center[0] - 18, center[1] + 2],
            [center[0] + 18, center[1] + 2],
            [center[0] + 12, center[1] + 18],
            [center[0] - 12, center[1] + 18]
        ], np.int32)
        pts = pts.reshape((-1, 1, 2))
        cv2.fillPoly(img, [pts], color)
        
    # Save image
    filename = f"{idx:05d}.png"
    filepath = os.path.join(OUT_DIR, filename)
    cv2.imwrite(filepath, img)
    
    return filename, int(has_glasses), int(has_beard)

print(f"Generating {NUM_IMAGES} synthetic cartoon faces...")
with open(CSV_PATH, 'w') as f:
    f.write("filename,glasses,beard\n")
    for i in range(NUM_IMAGES):
        fname, glasses, beard = generate_face(i)
        f.write(f"{fname},{glasses},{beard}\n")
        if (i+1) % 1000 == 0:
            print(f"Generated {i+1}/{NUM_IMAGES} images.")

print("Done! Data saved to cartoonset_data/ and attributes to cartoonset_attributes.csv")
