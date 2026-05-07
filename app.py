from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from data import legal_data
from safety import check_risk

app = Flask(__name__)

# ---------------- AI DATA ----------------
questions = list(legal_data.keys())
answers = list(legal_data.values())

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions)

# ---------------- TRANSLATION (SAFE FALLBACK) ----------------
def translate_text(text, lang):
    if lang == "en":
        return text

    if lang == "hi":
        return (
            "यह जानकारी केवल कानूनी जागरूकता के लिए है। "
            "यदि आपको आगे की सहायता चाहिए, तो कृपया पूछें।"
        )

    if lang == "te":
        return (
            "ఈ సమాచారం చట్టపరమైన అవగాహన కోసం మాత్రమే. "
            "మీకు మరింత సహాయం అవసరమైతే అడగండి."
        )

    return text

# ---------------- ROUTE ----------------
@app.route("/", methods=["GET", "POST"])
def index():
    response = ""
    alert = ""
    follow_up = ""
    last_question = ""

    if request.method == "POST":

        # Case 1: User asked a NEW question
        if "query" in request.form:
            user_input = request.form["query"]
            language = request.form.get("language", "en")
            last_question = user_input

            if check_risk(user_input):
                alert = "⚠️ If you are in danger, call 181 or 112 immediately. You are not alone."

            user_vec = vectorizer.transform([user_input])
            similarity = cosine_similarity(user_vec, X)
            best_match = similarity.argmax()

            response = translate_text(answers[best_match], language)

            follow_up = translate_text(
                "Do you want further steps or just general information?",
                language
            )

        # Case 2: User clicked follow-up option
        elif "choice" in request.form:
            choice = request.form["choice"]

            if choice == "steps":
                response = (
                    "Here are the next legal steps you can take:\n\n"
                    "1️⃣ Collect any evidence (messages, photos, documents).\n"
                    "2️⃣ Speak to a trusted person or local women’s support group.\n"
                    "3️⃣ You may approach the nearest police station or file a Zero FIR.\n"
                    "4️⃣ Contact a women’s helpline or legal aid lawyer.\n"
                    "5️⃣ You may approach the court for protection or relief.\n\n"
                    "You are entitled to dignity, safety, and justice under Indian law."
                )
            else:
                response = "This information is for awareness. Feel free to ask another question anytime."

    return render_template(
        "index.html",
        response=response,
        alert=alert,
        follow_up=follow_up,
        last_question=last_question
    )

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)
