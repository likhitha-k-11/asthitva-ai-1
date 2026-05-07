risk_words = ["hit", "afraid", "forced", "threat", "violence", "abuse"]

def check_risk(text):
    for word in risk_words:
        if word in text.lower():
            return True
    return False
