import joblib
from preprocess import full_preprocess

# Load trained model and label encoder
model = joblib.load("../models/cyberbullying_model.pkl")
encoder = joblib.load("../models/label_encoder.pkl")


def predict_cyberbullying(text: str):
    """
    Predict cyberbullying category for a given tweet.
    """

    # preprocess text
    cleaned_text = full_preprocess(text)

    # model prediction
    prediction = model.predict([cleaned_text])

    # convert label back to original class
    label = encoder.inverse_transform(prediction)

    return label[0]


if __name__ == "__main__":

    print("Cyberbullying Detection System")
    print("-------------------------------")

    user_input = input("Enter a tweet: ")

    result = predict_cyberbullying(user_input)

    print(f"\nTweet: {user_input}")
    print(f"Predicted Cyberbullying Type: {result}")