from flask import Flask, request, jsonify
from flask_cors import CORS
from rag import rag_answer
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
CORS(app)

@app.route("/ui")
def ui():
    return render_template("index.html")

@app.route("/")
def home():
    return "REC Chatbot is running"

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_msg = data.get("message", "")

    if not user_msg:
        return jsonify({"response": "Please enter a message"})

    response = rag_answer(user_msg)

    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True)