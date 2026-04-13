from transformers import pipeline, AutoTokenizer
from PIL import Image
import torch
from torchvision import models, transforms

tokenizer = AutoTokenizer.from_pretrained("my_model")

text_model = pipeline(
    "text-classification",
    model="my_model",
    tokenizer=tokenizer
)

TOXIC_WORDS = {"stupid","idiot","hate","kill","fool","shut up","worst"}

def keyword_check(text):
    return any(w in text.lower() for w in TOXIC_WORDS)


def predict_text(text):

    if keyword_check(text):
        return 0.95, "KEYWORD_TOXIC"

    result = text_model(text)[0]

    label = result["label"]
    score = float(result["score"])

    if label == "LABEL_1":
        score = score
    else:
        score = 1 - score

    score = min(1.0, score * 1.8)

    return score, label


image_model = models.resnet18(weights="DEFAULT")
image_model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

def predict_image(image_file):

    if not image_file:
        return 0

    img = Image.open(image_file).convert("RGB")
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = image_model(img)

    return torch.softmax(output, dim=1).max().item()