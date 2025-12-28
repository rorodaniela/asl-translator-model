import os
import pickle

import mediapipe as mp
import cv2
import matplotlib.pyplot as plt
import numpy as np

# Initialize Mediapipe Hand Landmarker
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode
HandLandmarksConnections = mp.tasks.vision.HandLandmarksConnections

# Create a hand landmarker instance with the image mode
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.IMAGE,
    min_hand_detection_confidence=0.3
)

DATA_DIR = './data'

data = []
labels = []

# Download the model file if it doesn't exist
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading hand landmarker model...")
    import urllib.request
    url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
    urllib.request.urlretrieve(url, model_path)
    print("Model downloaded successfully!")

# Load images and extract hand landmarks
with HandLandmarker.create_from_options(options) as landmarker:
    for dir_ in os.listdir(DATA_DIR):
        # print(f"Processing directory: {dir_}")
        dir_path = os.path.join(DATA_DIR, dir_)
        if not os.path.isdir(dir_path):
            continue

        for img_path in os.listdir(dir_path):
            # print(f"Processing image: {img_path}")
            if not img_path.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            data_aux = []
            x_ = []
            y_ = []

            img = cv2.imread(os.path.join(dir_path, img_path))
            if img is None:
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Convert to MediaPipe Image format
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

            # Detect hand landmarks
            results = landmarker.detect(mp_image)

            if results.hand_landmarks:
                for hand_landmarks in results.hand_landmarks:
                    # Visualize
                    # plt.figure(figsize=(10, 10))
                    # plt.imshow(img_rgb)
                    # plt.title(f"Class: {dir_}")

                    # # Get image dimensions
                    # h, w, _ = img_rgb.shape

                    # # Define colors for each finger
                    # # Hand landmarks: 0=wrist, 1-4=thumb, 5-8=index, 9-12=middle, 13-16=ring, 17-20=pinky
                    # finger_colors = {
                    #     'wrist': '#FFFFFF',      # White
                    #     'thumb': '#FF0000',      # Red
                    #     'index': '#00FF00',      # Green
                    #     'middle': '#0000FF',     # Blue
                    #     'ring': '#FFFF00',       # Yellow
                    #     'pinky': '#FF00FF'       # Magenta
                    # }

                    # # Define landmark indices for each finger
                    # landmark_groups = {
                    #     'wrist': [0],
                    #     'thumb': [1, 2, 3, 4],
                    #     'index': [5, 6, 7, 8],
                    #     'middle': [9, 10, 11, 12],
                    #     'ring': [13, 14, 15, 16],
                    #     'pinky': [17, 18, 19, 20]
                    # }

                    # # Draw landmarks with different colors
                    # for finger, indices in landmark_groups.items():
                    #     color = finger_colors[finger]
                    #     for idx in indices:
                    #         landmark = hand_landmarks[idx]
                    #         x_px = landmark.x * w
                    #         y_px = landmark.y * h
                    #         plt.plot(x_px, y_px, 'o', color=color, markersize=8,
                    #                markeredgecolor='black', markeredgewidth=1)

                    # # Draw connections with matching colors
                    # connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
                    # for connection in connections:
                    #     start_idx = connection.start
                    #     end_idx = connection.end

                    #     # Determine color based on which finger the connection belongs to
                    #     color = '#808080'  # Default gray
                    #     for finger, indices in landmark_groups.items():
                    #         if start_idx in indices and end_idx in indices:
                    #             color = finger_colors[finger]
                    #             break
                    #         elif start_idx in indices or end_idx in indices:
                    #             if finger != 'wrist':
                    #                 color = finger_colors[finger]
                    #                 break

                    #     start_landmark = hand_landmarks[start_idx]
                    #     end_landmark = hand_landmarks[end_idx]

                    #     start_x = start_landmark.x * w
                    #     start_y = start_landmark.y * h
                    #     end_x = end_landmark.x * w
                    #     end_y = end_landmark.y * h

                    #     plt.plot([start_x, end_x], [start_y, end_y], '-',
                    #            color=color, linewidth=2.5)

                    # plt.axis('off')

                    # Extract landmark coordinates
                    for i in range(len(hand_landmarks)):
                        x = hand_landmarks[i].x
                        y = hand_landmarks[i].y
                        x_.append(x)
                        y_.append(y)

                    # Normalize landmarks relative to bounding box
                    for i in range(len(hand_landmarks)):
                        x = hand_landmarks[i].x
                        y = hand_landmarks[i].y
                        data_aux.append(x - min(x_))
                        data_aux.append(y - min(y_))

                    data.append(data_aux)
                    labels.append(dir_)
                    print(f"Processed {dir_}/{img_path}")

                    # visualize
                    # plt.figure()
                    # plt.imshow(img_rgb)

# plt.show()  # Uncomment to visualize

# Save the processed data
# print(f"\nTotal samples collected: {len(data)}")
# print(f"Saving to data.pickle...")
f = open('data.pickle', 'wb')
pickle.dump({'data': data, 'labels': labels}, f)
f.close()
print("Dataset created successfully!")