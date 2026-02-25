from flask import Flask, request, jsonify
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# --- 1. Tiny Training Dataset ---
# (We put this right in the code so it works instantly in Docker)
training_data = [
    "Win a free iPhone now", "You have won a lottery", "Click here to claim your prize",
    "URGENT! Your account has been compromised. Update now.", "Congratulations, you've been selected!",
    "Hey, are we still meeting tomorrow?", "Can you send me the lab report?", "Lunch at 12?",
    "Did you push the code to GitHub?", "Let's study for the exam later."
]
# Labels: 'spam' for the first 5, 'ham' (normal) for the last 5
labels = ["spam", "spam", "spam", "spam", "spam", "ham", "ham", "ham", "ham", "ham"]

# --- 2. Train the AI Model ---
vectorizer = CountVectorizer()
X_train = vectorizer.fit_transform(training_data)

model = MultinomialNB()
model.fit(X_train, labels)

# --- 3. The Web Routes ---
@app.route('/')
def home():
    return jsonify({
        "Status": "Active",
        "Project": "Mounish Real-Time AI Spam Detection API",
        "Instructions": "Send a POST request to /predict with a 'message' to analyze."
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        message = data.get('message', '')
        
        if not message:
            return jsonify({"error": "Please provide a message"}), 400
        
        # AI prediction
        vectorized_msg = vectorizer.transform([message])
        prediction = model.predict(vectorized_msg)[0]
        
        return jsonify({
            "User_Message": message,
            "AI_Analysis_Result": prediction.upper()
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)