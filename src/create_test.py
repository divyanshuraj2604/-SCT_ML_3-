import cv2
from skimage import data

img = data.chelsea()  # cat image
cv2.imwrite("../test.jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

print("Test image created!")