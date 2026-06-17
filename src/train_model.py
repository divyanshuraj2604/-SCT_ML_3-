from preprocess import prepare_data
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import pickle
import os

if not os.path.exists("../model"):
    os.makedirs("../model")

X, y = prepare_data()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = SVC(kernel='linear')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

with open("../model/svm_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved!")