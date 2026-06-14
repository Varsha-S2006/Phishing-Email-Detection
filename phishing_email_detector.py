"""
Phishing Email Detection Model
--------------------------------
Trains a Scikit-learn classifier to detect phishing emails based on
textual content and URL-based features. Displays accuracy, classification
report, and confusion matrix.
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)


# ──────────────────────────────────────────────────────────────────────────
# 1. SAMPLE DATASET
# (In a real project, load from a CSV: pd.read_csv("emails.csv"))
# ──────────────────────────────────────────────────────────────────────────
data = {
    "text": [
        "Dear user, your account has been suspended. Click here to verify your identity immediately: http://secure-login-update.com/verify",
        "Hi team, please find attached the quarterly report for review before our meeting tomorrow.",
        "URGENT: Your PayPal account has been limited. Login now at http://paypal-security-check.net to restore access.",
        "Hey John, are we still on for lunch tomorrow at 1pm? Let me know.",
        "Congratulations! You have won a $1000 gift card. Claim your prize now: http://free-giftcard-claim.com",
        "Reminder: Your dentist appointment is scheduled for Thursday at 10am.",
        "Your Apple ID has been locked due to suspicious activity. Verify your information here: http://apple-id-verify-account.com",
        "Please review the attached invoice and let me know if you have any questions.",
        "Security Alert: Unusual sign-in attempt detected. Confirm your password at http://bank-secure-alert.com immediately.",
        "Hi Sarah, here are the notes from today's meeting. Let me know if I missed anything.",
        "Your account will be suspended in 24 hours unless you confirm your details: http://verify-now-account.com",
        "Thanks for your email. I'll get back to you by end of day.",
        "Update your billing information to avoid service interruption: http://update-billing-now.com/login",
        "Looking forward to catching up next week, let me know your availability.",
        "Your password will expire soon. Click here to reset: http://reset-password-secure.com",
        "Attached is the signed contract for your records.",
        "Verify your bank account now to avoid permanent suspension: http://bank-verify-secure-login.com",
        "Can you send me the updated project timeline by Friday?",
        "We detected a login from a new device. If this wasn't you, secure your account here: http://account-security-check.net",
        "Happy birthday! Hope you have a wonderful day.",
        "Your invoice #4521 is overdue. Pay immediately to avoid penalties: http://pay-invoice-now.net",
        "Team, the server maintenance is scheduled for this weekend.",
        "Click here to confirm your subscription renewal or your account will be terminated: http://renew-subscription-now.com",
        "Let's schedule a call to discuss the proposal next Monday.",
        "Dear customer, your card has been charged $499.99. If you did not authorize this, click here: http://dispute-charge-now.com",
        "Please find the meeting agenda attached for tomorrow's discussion.",
        "Your Netflix membership has been suspended. Update payment info: http://netflix-billing-update.com",
        "Good morning, just checking in on the status of the report.",
        "Action required: Validate your email account within 24 hours or it will be deactivated: http://email-validation-required.com",
        "Thanks for joining the call earlier, here's a summary of action items.",
    ],
    "label": [
        "phishing", "safe", "phishing", "safe", "phishing", "safe",
        "phishing", "safe", "phishing", "safe", "phishing", "safe",
        "phishing", "safe", "phishing", "safe", "phishing", "safe",
        "phishing", "safe", "phishing", "safe", "phishing", "safe",
        "phishing", "safe", "phishing", "safe", "phishing", "safe",
    ],
}

df = pd.DataFrame(data)


# ──────────────────────────────────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ──────────────────────────────────────────────────────────────────────────
URL_PATTERN = re.compile(r"http[s]?://", re.IGNORECASE)
SUSPICIOUS_WORDS = [
    "urgent", "verify", "suspend", "click here", "confirm", "update",
    "account", "password", "security", "alert", "limited", "immediately",
    "winner", "congratulations", "claim", "expire", "validate", "login",
]


def count_urls(text: str) -> int:
    return len(URL_PATTERN.findall(text))


def count_suspicious_words(text: str) -> int:
    text_lower = text.lower()
    return sum(text_lower.count(word) for word in SUSPICIOUS_WORDS)


def has_ip_or_suspicious_domain(text: str) -> int:
    # Flags raw IP addresses in URLs or long hyphenated domains often used in phishing
    return int(bool(re.search(r"http[s]?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", text))
                or bool(re.search(r"http[s]?://[\w-]{15,}", text)))


def extract_numeric_features(text_series: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "url_count": text_series.apply(count_urls),
        "suspicious_word_count": text_series.apply(count_suspicious_words),
        "text_length": text_series.apply(len),
        "exclamation_count": text_series.apply(lambda t: t.count("!")),
        "suspicious_domain_flag": text_series.apply(has_ip_or_suspicious_domain),
    })


# Build numeric feature dataframe
numeric_features = extract_numeric_features(df["text"])
df = pd.concat([df, numeric_features], axis=1)

print("Sample feature-engineered data:")
print(df.head())
print()


# ──────────────────────────────────────────────────────────────────────────
# 3. TRAIN / TEST SPLIT
# ──────────────────────────────────────────────────────────────────────────
X = df[["text", "url_count", "suspicious_word_count", "text_length",
        "exclamation_count", "suspicious_domain_flag"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)


# ──────────────────────────────────────────────────────────────────────────
# 4. BUILD PIPELINE (TF-IDF on text + scaled numeric features)
# ──────────────────────────────────────────────────────────────────────────
numeric_cols = ["url_count", "suspicious_word_count", "text_length",
                 "exclamation_count", "suspicious_domain_flag"]

preprocessor = ColumnTransformer(
    transformers=[
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=500), "text"),
        ("scaler", StandardScaler(), numeric_cols),
    ]
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
])


# ──────────────────────────────────────────────────────────────────────────
# 5. TRAIN MODEL
# ──────────────────────────────────────────────────────────────────────────
model.fit(X_train, y_train)


# ──────────────────────────────────────────────────────────────────────────
# 6. EVALUATE MODEL
# ──────────────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2%}\n")

print("Classification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
print("Confusion Matrix:")
print(cm)


# ──────────────────────────────────────────────────────────────────────────
# 7. PLOT CONFUSION MATRIX
# ──────────────────────────────────────────────────────────────────────────
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
disp.plot(cmap="Blues")
plt.title("Phishing Email Detection — Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()


# ──────────────────────────────────────────────────────────────────────────
# 8. PREDICT ON NEW / UNSEEN EMAILS
# ──────────────────────────────────────────────────────────────────────────
def classify_email(email_text: str) -> str:
    features = extract_numeric_features(pd.Series([email_text]))
    sample = pd.DataFrame({
        "text": [email_text],
        "url_count": features["url_count"],
        "suspicious_word_count": features["suspicious_word_count"],
        "text_length": features["text_length"],
        "exclamation_count": features["exclamation_count"],
        "suspicious_domain_flag": features["suspicious_domain_flag"],
    })
    prediction = model.predict(sample)[0]
    probability = model.predict_proba(sample)[0]
    confidence = max(probability)
    return f"{prediction.upper()} (confidence: {confidence:.2%})"


test_emails = [
    "Your account has been compromised. Click here to verify now: http://secure-account-check.com",
    "Hi, can we reschedule our meeting to 3pm tomorrow?",
    "FINAL NOTICE: Confirm your identity immediately or your account will be permanently closed http://identity-confirm-now.net",
]

print("\nPredictions on new emails:")
for email in test_emails:
    result = classify_email(email)
    print(f"- {email[:60]}... --> {result}")
