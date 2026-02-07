import torch
import cv2
from PIL import Image
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

import time 
from glob import glob

model_name = "PekingU/rtdetr_r50vd"

processor = RTDetrImageProcessor.from_pretrained(model_name)
model = RTDetrForObjectDetection.from_pretrained(model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
model.to(device)
model.eval()

image_path = "test2.jpeg"
image = Image.open(image_path).convert("RGB")

inputs = processor(images=image, return_tensors="pt").to(device)

with torch.no_grad():
    outputs = model(**inputs)

target_sizes = torch.tensor([image.size[::-1]]).to(device)

results = processor.post_process_object_detection(
    outputs,
    target_sizes=target_sizes,
    threshold=0.5
)[0]

# img = cv2.imread(image_path)

# for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
#     class_name = model.config.id2label[label.item()]

#     if class_name == "person":
#         x1, y1, x2, y2 = box.int().tolist()
#         cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
#         cv2.putText(img, f"person {score:.2f}", (x1, y1-10),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

# cv2.imshow("RT-DETRv2", img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()