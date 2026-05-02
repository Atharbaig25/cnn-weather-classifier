# Weather Image Classifier — CNN with PyTorch

A Convolutional Neural Network that classifies weather 
images into 4 categories with 92% accuracy.

## Categories
- Cloudy
- Rain  
- Shine
- Sunrise

## Results
- Final Test Accuracy: 92%
- Architecture: ResNet18 with Transfer Learning
- Training images: 900
- Testing images: 225

## Sample Predictions
| Image | Prediction | Confidence |
|---|---|---|
| cloudy1.jpg | CLOUDY | 87.6% |
| rain1.jpg | RAIN | 87.8% |
| shine1.jpg | SHINE | 98.4% |
| sunrise1.jpg | SUNRISE | 93.5% |

## Training Curves
![Training](outputs/training_curves.png)

## Tech Stack
- Python
- PyTorch
- ResNet18 (Transfer Learning)
- Torchvision
- Pillow
- Matplotlib

## Dataset
1,125 weather images across 4 categories from Kaggle.

## How To Run
pip install torch torchvision pillow matplotlib
python notebooks/step1_train.py
python notebooks/step2_predict.py

## Key Learning
Transfer Learning allows us to achieve 92% accuracy 
with only 1,125 images by leveraging ResNet18 pre-trained 
on 1.2 million ImageNet images.

## Author
Athar Baig — CS Student, NUML University Hyderabad