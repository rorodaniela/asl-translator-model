# ASL Sign Language Translator

A real-time American Sign Language (ASL) recognition system that uses computer vision and machine learning to translate hand gestures into letters.

## Overview

This project combines **Deep Learning** (for hand detection) and **Machine Learning** (for sign classification) to recognize ASL hand signs in real-time through a webcam.

### Technical Approach

- **Computer Vision Framework**: MediaPipe Hand Landmarker
- **Deep Learning**: Pre-trained neural network for hand detection and landmark extraction
- **Machine Learning**: Random Forest Classifier for sign classification
- **Feature Engineering**: Normalized 21-point hand landmarks (42 features: x, y coordinates)

## Project Architecture

```
Camera Input
    ↓
[Deep Learning] MediaPipe detects hand & extracts 21 landmarks
    ↓
Feature Normalization (relative to bounding box)
    ↓
[Machine Learning] Random Forest Classifier
    ↓
Predicted ASL Letter (A, B, L)
```

## Requirements

- Python 3.9.6
- Webcam/Camera

### Dependencies

```
opencv-python
mediapipe>=0.10.0
scikit-learn==1.2.0
matplotlib>=3.5.0
numpy<2.0
```

## Installation

### 1. Create Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate  # On macOS/Linux
# or
.venv\Scripts\activate  # On Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Verify Installation

The MediaPipe hand landmarker model (`hand_landmarker.task`) will be automatically downloaded when you first run the dataset creation script.

## Usage

### Step 1: Collect Training Data

Collect images for each ASL sign you want to recognize:

```bash
python3 collect_images.py
```

**Instructions:**
- The script will capture 100 images for each of 3 classes (0, 1, 2)
- For each class, position your hand to show the sign
- Press 'Q' when ready to start capturing
- Images will be saved to `./data/0/`, `./data/1/`, `./data/2/`

**Configuration:**
- `number_of_classes = 3` - Number of different signs to collect
- `dataset_size = 100` - Images per class

### Step 2: Create Dataset

Process collected images and extract hand landmarks:

```bash
python3 create_dataset.py
```

**What it does:**
- Detects hands in all collected images
- Extracts 21 landmark points per hand
- Normalizes coordinates relative to bounding box
- Saves processed data to `data.pickle`

**Note:** Only images with successfully detected hands will be included in the dataset.

### Step 3: Train the Classifier

Train the Random Forest model on your dataset:

```bash
python3 train_classifier.py
```

**Output:**
- Displays training data and labels
- Shows classification accuracy on test set (20% of data)
- Saves trained model to `model.p`

**Example output:**
```
85.0% of samples were classified correctly!
```

### Step 4: Run Real-Time Inference

Use the trained model to recognize signs in real-time:

```bash
python3 inference_classifier.py
```

**Controls:**
- Press 'Q' to quit

**What you'll see:**
- Live webcam feed
- Green landmarks and connections on detected hands
- Black bounding box around hand
- Predicted letter above the bounding box

## Project Structure

```
asl-model/
├── collect_images.py          # Data collection script
├── create_dataset.py           # Feature extraction from images
├── train_classifier.py         # Model training
├── inference_classifier.py     # Real-time prediction
├── requirements.txt            # Python dependencies
├── hand_landmarker.task       # MediaPipe model (auto-downloaded)
├── data/                      # Training images
│   ├── 0/                     # Class 0 images
│   ├── 1/                     # Class 1 images
│   └── 2/                     # Class 2 images
├── data.pickle                # Processed training data
└── model.p                    # Trained classifier model
```

## How It Works

### 1. Hand Detection & Landmark Extraction

MediaPipe Hand Landmarker detects hands and extracts 21 3D landmarks:

```
Hand Landmarks (21 points):
- Landmark 0: Wrist
- Landmarks 1-4: Thumb
- Landmarks 5-8: Index finger
- Landmarks 9-12: Middle finger
- Landmarks 13-16: Ring finger
- Landmarks 17-20: Pinky
```

### 2. Feature Engineering

For each hand:
- Extract x, y coordinates for all 21 landmarks (42 values)
- Normalize coordinates relative to hand bounding box:
  ```python
  normalized_x = x - min(all_x_values)
  normalized_y = y - min(all_y_values)
  ```
- This makes the features scale-invariant

### 3. Classification

Random Forest Classifier learns patterns in normalized landmarks to classify signs:
- Input: 42 features (21 landmarks × 2 coordinates)
- Output: Predicted class (0, 1, or 2)
- Maps to ASL letters via `labels_dict = {0: 'A', 1: 'B', 2: 'L'}`

## Customization

### Add More Signs

1. **Update `collect_images.py`:**
   ```python
   number_of_classes = 5  # Change from 3 to 5
   ```

2. **Collect data for new classes** (will create folders 3 and 4)

3. **Update `inference_classifier.py`:**
   ```python
   labels_dict = {0: 'A', 1: 'B', 2: 'L', 3: 'C', 4: 'D'}
   ```

4. **Re-run steps 2-4**

### Change Camera

If your camera is not at index 0, update in `collect_images.py` and `inference_classifier.py`:
```python
cap = cv2.VideoCapture(1)  # Try 1, 2, etc.
```

### Adjust Dataset Size

In `collect_images.py`:
```python
dataset_size = 200  # Collect more images per class
```

## Troubleshooting

### Camera Not Found
```
Error: Could not open camera
```
**Solution:** Find your camera index:
```python
python3 -c "import cv2; [print(f'Camera {i}: {cv2.VideoCapture(i).isOpened()}') for i in range(5)]"
```

### Not Enough Training Samples
```
ValueError: The least populated class in y has only 1 member
```
**Solution:** Make sure you ran `create_dataset.py` and it processed multiple images per class. Check:
```python
python3 -c "import pickle; d=pickle.load(open('data.pickle','rb')); print(f'Samples: {len(d[\"labels\"])}')"
```

### Hand Not Detected

**Solutions:**
- Ensure good lighting
- Position hand clearly in frame
- Try different hand orientations
- Lower detection confidence in `create_dataset.py`:
  ```python
  min_hand_detection_confidence=0.2
  ```

### Import Errors (MediaPipe)

**Solution:** Make sure you're using the virtual environment:
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Technical Details

### MediaPipe API Version

This project uses **MediaPipe 0.10+** which has a different API than older versions:
- Uses `mp.tasks.vision.HandLandmarker` instead of `mp.solutions.hands`
- Requires task model file (`hand_landmarker.task`)
- Video mode uses `detect_for_video()` with timestamps

### Model Performance

Factors affecting accuracy:
- **Dataset size**: More images per class = better accuracy
- **Hand positioning**: Consistent hand orientation during training and inference
- **Lighting conditions**: Similar lighting between training and inference
- **Background**: Plain backgrounds work best
- **Hand visibility**: All landmarks should be visible

### Feature Vector

Each sample is represented as a 42-dimensional feature vector:
```
[x0_norm, y0_norm, x1_norm, y1_norm, ..., x20_norm, y20_norm]
```

Where each coordinate is normalized relative to the hand's bounding box.

## Future Improvements

- [ ] Support for dynamic signs (motion-based signs)
- [ ] Multi-hand detection and classification
- [ ] Deep learning-based classifier (CNN/LSTM)
- [ ] Larger ASL alphabet coverage
- [ ] Mobile app deployment
- [ ] Data augmentation for better generalization
- [ ] Confidence scores in predictions
- [ ] Sign language phrase recognition

## License

This project is open source and available for educational purposes.

## Acknowledgments

- **MediaPipe** by Google for hand detection and landmark extraction
- **scikit-learn** for machine learning algorithms
- **OpenCV** for computer vision utilities
