import pandas as pd
from sklearn.linear_model import LogisticRegression
import pickle

data = pd.read_csv("placement.csv")

X = data[['cgpa', 'aptitude_score', 'communication_skill', 'internships', 'projects']]
y = data['placed']

model = LogisticRegression()
model.fit(X, y)

with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model trained successfully!")