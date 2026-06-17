import cv2
import pickle

IMG_SIZE = 100

model = pickle.load(open("../model/svm_model.pkl", "rb"))

img = cv2.imread("../test.jpg", cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img.flatten().reshape(1, -1)

prediction = model.predict(img)

if prediction == 0:
    print("Cat 🐱")
else:
    print("Dog 🐶")