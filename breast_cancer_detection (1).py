
# Install required libraries
# !pip install transformers timm pillow requests

from transformers import pipeline
import requests
from PIL import Image, ImageDraw, ImageFont

# --------- FIRST IMAGE DETECTION ---------
# Set up the object detection pipeline with a specialized model
detector = pipeline("object-detection", model="facebook/detr-resnet-50")

# Image URL 1
image_url = "https://prod-images-static.radiopaedia.org/images/1396118/b73eab20f8ce05a91b01c2b554f83e_big_gallery.jpg"

# Perform object detection on the image
output = detector(image_url)

# Load the image from the URL
image = Image.open(requests.get(image_url, stream=True).raw)
draw = ImageDraw.Draw(image)

# Define colors
color = (255, 0, 0)
outline_color = (255, 0, 0)

# Font settings
try:
    font = ImageFont.truetype("arial.ttf", 15)
except IOError:
    font = ImageFont.load_default()

# Process results
contains_cancer = False
for result in output:
    box = result["box"]
    confidence = result["score"]
    label = result["label"]
    if "person" in label.lower() and confidence > 0.5:  # Adjust label condition as needed
        contains_cancer = True
    draw.rectangle(((box["xmin"], box["ymin"]), (box["xmax"], box["ymax"])), outline=outline_color)
    draw.text((box["xmin"], box["ymin"] - 10), f"{label}: {confidence:.2f}", fill=color, font=font)

# Show and save
image.show()
image.save("annotated_image_1.jpg")
print("The image contains cancer." if contains_cancer else "The image does not contain cancer.")

# --------- SECOND IMAGE DETECTION ---------
image_url = "https://tse2.mm.bing.net/th?id=OIP.ENQUvUAkDChJSP8OnUcLbQHaFj&pid=Api&P=0&h=220"
output = detector(image_url)

image = Image.open(requests.get(image_url, stream=True).raw)
draw = ImageDraw.Draw(image)

try:
    font = ImageFont.truetype("arial.ttf", 15)
except IOError:
    font = ImageFont.load_default()

contains_cancer = False
for result in output:
    box = result["box"]
    confidence = result["score"]
    label = result["label"]
    if "person" in label.lower() and confidence > 0.5:
        contains_cancer = True
    draw.rectangle(((box["xmin"], box["ymin"]), (box["xmax"], box["ymax"])), outline=outline_color)
    draw.text((box["xmin"], box["ymin"] - 10), f"{label}: {confidence:.2f}", fill=color, font=font)

image.show()
image.save("annotated_image_2.jpg")
print("The image contains cancer." if contains_cancer else "The image does not contain cancer.")
