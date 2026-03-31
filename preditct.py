import torch
from torchvision import transforms, models
from PIL import Image

class_names = ['beach','desert','forest','mountain']

model = models.mobilenet_v2()

model.classifier[1] = torch.nn.Linear(
    model.last_channel,
    4
)

model.load_state_dict(torch.load("landscape_model.pth"))

model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

img = Image.open("test.jpg")

img = transform(img).unsqueeze(0)

output = model(img)

pred = torch.argmax(output)

print("Prediction:", class_names[pred])