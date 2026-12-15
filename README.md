# LeafLens
LeafLens analyzes a leaf photo, predicts its plant and likely disease class, and provides simple care guidance.
# LeafLens

**LeafLens** analyzes a leaf photo, predicts its plant and likely disease class, and provides simple care guidance.

## The problem

Plant diseases can be difficult to identify from appearance alone. People may not know what a leaf symptom means or where to begin when seeking help.

## Our solution

LeafLens lets a user upload a leaf image and receive a prediction from a model trained on PlantVillage. It can classify images into 38 plant and disease or healthy-leaf categories.

When local Ollama integration is enabled, the backend sends the predicted class to Llama 3.2 1B. Llama explains the prediction and provides brief information about symptoms, prevention, and basic care.

## What makes LeafLens different

- **One upload, two steps:** the image classifier predicts a class, then Llama explains that class in simple language.
- **Local language model:** Llama runs through Ollama on the local computer; the app does not need a paid language-model API.
- **Clear results:** the app can show the predicted crop, disease, confidence, and concise guidance together.
- **Modular structure:** frontend, backend, classifier, and Llama connection are kept separate for easier changes.

## How to use LeafLens

1. Start the backend and frontend.
2. Make sure Ollama is running and the `llama3.2:1b` model is installed.
3. Open LeafLens in your browser.
4. Upload a clear photo of one leaf.
5. Review the predicted class, confidence, and care information.

Use a clear, well-lit image with the leaf filling most of the frame. The model recognizes only the 38 classes it was trained on.

## How it works

1. The frontend sends the uploaded image to the backend.
2. The backend preprocesses the image and runs the PyTorch classifier.
3. The classifier returns a predicted class and confidence score.
4. The backend sends the predicted class name to Ollama.
5. Llama generates a short explanation and basic care suggestions.
6. The backend returns the prediction and advice for the frontend to display.

Llama explains the classifier's prediction; it does not independently diagnose the image.

## Technology

- **Model training and image classification:** Python, PyTorch, Torchvision
- **Dataset preparation:** NumPy and scikit-learn
- **Image handling:** Pillow (PIL)
- **Backend:** Python and FastAPI
- **Language model:** Llama 3.2 1B running locally with Ollama
- **Frontend:** [Add the framework and tools used by this project, such as React, JavaScript, and CSS]

## Model training

The classifier is based on MobileNetV3 Small, pretrained on ImageNet and fine-tuned for the 38 PlantVillage classes.

Training used image resizing and augmentation, including rotation, flipping, cropping, and small color changes. The model was trained for three epochs on a Kaggle Tesla T4 GPU.

- Training images: 36,927
- Validation images: 6,517
- Final validation accuracy: 96.87%
- Saved model: `plant_disease_mobilenet_v3.pth`

The accuracy is measured on the PlantVillage validation split. It does not guarantee the same performance on photos taken in different lighting, backgrounds, or field conditions.

## Project setup

### Requirements

- Python and the backend dependencies listed in `backend/requirements.txt`
- Ollama installed locally
- The trained checkpoint file at the model path configured by the backend
- The frontend dependencies listed in `frontend/package.json`

### Install the language model

```bash
ollama pull llama3.2:1b
