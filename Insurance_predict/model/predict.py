import pickle
import pandas as pd

# import the ml model
with open('model/model.pkl', 'rb') as f:
    model = pickle.load(f)

#MLFLOW but for time being its manual added 
MODEL_VERSION ='1.0.0'

# get class label formt model (important for mathing probabilities to class names)
class_lables = model.classes_.tolist()

def predict_output(user_input: dict) :

    df = pd.DataFrame([user_input])

# predict class name
    predict_class = model.predict(df)[0]


# get probabilties for all the classe 
    probabilities = model.predict_proba(df)[0]
    confidence = max(probabilities)

# creating map of the class names and thier responsibilities : {class_name : probability}
    class_probs = dict(zip(class_lables, map(lambda p: round(p, 4), probabilities)))

    return {
        'predicted_category': predict_class,
        'confidence': round(confidence,4),
        'class_probabilities': class_probs
    }