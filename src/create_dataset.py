import os
from skimage import data
import cv2

base = "../dataset/train"
cats = os.path.join(base, "cats")
dogs = os.path.join(base, "dogs")

os.makedirs(cats, exist_ok=True)
os.makedirs(dogs, exist_ok=True)

cat_img = data.chelsea()     # real cat image
dog_img = data.astronaut()   # use as dog

for i in range(200):
    cv2.imwrite(f"{cats}/cat_{i}.jpg", cv2.cvtColor(cat_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(f"{dogs}/dog_{i}.jpg", cv2.cvtColor(dog_img, cv2.COLOR_RGB2BGR))

print("Dataset created!")