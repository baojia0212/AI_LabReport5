# Image Classification Web Application Using ResNet18

**Course: BSD3513 Introduction to Artificial Intelligence**

**Topic: Chapter 5: Computer Vision (Lab Report 5 - Question 2)**

# Project Overview

A simple CPU-based image classification web application developed using PyTorch and Streamlit. The application uses a pre-trained ResNet18 model trained on the ImageNet dataset to recognise and classify images into 1,000 predefined object categories.

Users can upload an image and view the top five predicted classes with their corresponding probabilities, presented through a prediction list, table and bar chart.

Try out the live app below!!

- **Live app:** https://ai-labreport5-computer-vision-image-classification.streamlit.app/

## Screenshots Example Output
### Test 1: Golden Retriever
![Golden Retriever](screenshots/Golden Retriever.png)

### Test 2: Sports Car
Blurred Golden Retriever
![Blur Golden Retriever](screenshots/Blur Golden Retriever.png)

### Test 3: Sports Car
![Sports Car](screenshots/Sport Car.png)

## Features

- **Image upload:** supports JPG, JPEG and PNG image formats.
- **Image preprocessing:** automatically applies the recommended transformations associated with the pre-trained ResNet18 weights.
- **CPU-based inference:** performs image classification without requiring a GPU.
- **Top-5 predictions:** displays the five most likely object categories with their corresponding probabilities.
- **Predictions table:** presents classification results in a structured table using Pandas.
- **Probability distribution:** visualises the prediction probabilities through a horizontal bar chart.
- **Model caching:** prevents unnecessary model reloading during application reruns.

## How it works

**Image representation.** The uploaded image is converted into RGB format, where each pixel is represented by numerical intensity values across three colour channels: Red, Green and Blue.

**Image preprocessing.** The recommended transformations are obtained directly from the pre-trained ResNet18 weights using `weights.transforms()`. These transformations include:

- Resizing the image.
- Centre cropping to 224 × 224 pixels.
- Converting the image into a numerical tensor.
- Normalising the pixel values using ImageNet mean and standard deviation.

**Image classification process.**

1. The user uploads an image through the Streamlit interface.
2. The image is converted into RGB format and preprocessed.
3. A batch dimension is added to produce an input tensor of shape `(1, 3, 224, 224)`.
4. The input tensor is passed to the pre-trained ResNet18 model using the CPU.
5. The model extracts visual features and generates output logits for 1,000 ImageNet classes.
6. The softmax function converts the logits into probabilities.
7. The five classes with the highest probabilities are selected using `torch.topk()`.
8. The classification results are displayed through a prediction list, table and bar chart.

### Model configuration

| **Attribute** | **Description** |
|---|---|
| Model | ResNet18 |
| Architecture | Convolutional Neural Network (CNN) |
| Training dataset | ImageNet |
| Pre-trained weights | `ResNet18_Weights.DEFAULT` |
| Number of classes | 1,000 |
| Input tensor shape | (1, 3, 224, 224) |
| Computing device | CPU |
| Model mode | Evaluation mode |
| Probability function | Softmax |
| Number of predictions | 5 |
| AI capability level | Artificial Narrow Intelligence (ANI) |

### Libraries used

| **Library** | **Purpose** |
|---|---|
| `streamlit` | Web application interface and visualisation |
| `torch` | Tensor operations and model inference |
| `torchvision` | Pre-trained ResNet18 model and image transformations |
| `Pillow` | Image loading and RGB conversion |
| `pandas` | Prediction table generation |

## Run locally

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run computer_vison.py
```

An internet connection is required to download the pre-trained ResNet18 weights when running the application for the first time.

## Example results

The application was tested using eight images with different object categories, image quality and visual characteristics.

| **Test Image** | **Top Prediction** | **Probability** | **Percentage** |
|---|---|---:|---:|
| Golden Retriever | Golden Retriever | 0.9732 | 97.32% |
| Sports Car | Sports Car | 0.9741 | 97.41% |
| Orange | Orange | 0.9027 | 90.27% |
| Blurred Golden Retriever | Golden Retriever | 0.9819 | 98.19% |
| Bicycle | Mountain Bike | 0.1467 | 14.67% |
| Mixed Fruit Basket | Banana | 0.5271 | 52.71% |

The results show that the model can recognise various object categories with high prediction probabilities. However, images with complex backgrounds or multiple objects may result in lower prediction probabilities.

## Limitations

- The model is limited to the 1,000 predefined ImageNet categories.
- Image quality, background complexity and object characteristics may affect classification results.
- The model performs single-label image classification and does not independently detect multiple objects within an image.
- A high prediction probability does not necessarily guarantee a correct classification.
