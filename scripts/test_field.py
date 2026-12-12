import os
import torch, torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import models, transforms

classes = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load("best_resnet18_noaug.pt", map_location="cpu"))
model.eval()

tf_eval = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

files = sorted(f for f in os.listdir("field")
               if f.lower().endswith((".jpg", ".jpeg", ".png")))
if not files:
    raise SystemExit("Aucune image trouvée dans le dossier 'field'.")

fig, axes = plt.subplots(1, len(files), figsize=(3.2 * len(files), 4.5), squeeze=False)
axes = axes[0]

for ax, f in zip(axes, files):
    img = Image.open(os.path.join("field", f)).convert("RGB")
    x = tf_eval(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), 1)[0]
    top = probs.topk(3)

    print(f)
    for p, i in zip(top.values, top.indices):
        print(f"   {classes[i][8:]:35s} {p:.2f}")

    ax.imshow(img); ax.axis("off")
    ax.set_title(f"{f[:18]}\nprédit : {classes[top.indices[0]][8:22]} ({top.values[0]:.2f})", fontsize=8)

plt.tight_layout()
plt.savefig("field_test.png", dpi=150)
plt.show()