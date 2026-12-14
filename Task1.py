import os
import random
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# Keep results reproducible across runs
random.seed(42)
np.random.seed(42)

# Support ticket templates across 5 categories and 3 priority levels
ticket_templates = [
    ("Billing", "High", [
        "I was charged twice for my monthly subscription on invoice #{id}",
        "Unauthorized duplicate payment deducted from my credit card today",
        "Urgent billing error my card was billed twice for order #{id}",
        "Double charge appeared on my bank statement please refund immediately",
        "Payment failed yet money was debited from my account for plan #{id}",
    ]),
    ("Billing", "Low", [
        "Where can I download my GST tax invoice for last month #{id}",
        "Need to update my company billing address on future receipts",
        "Can you send a copy of my annual subscription receipt #{id}",
        "How do I switch from monthly to yearly billing cycle",
        "Requesting itemized invoice PDF for accounting records #{id}",
    ]),
    ("Technical", "High", [
        "Production API is returning 500 internal server error since morning",
        "App crashes immediately on login blocking our entire team #{id}",
        "Database sync is completely down and webhooks are failing",
        "Critical outage dashboard fails to load with timeout error #{id}",
        "Authentication token endpoint broken unable to access workspace",
    ]),
    ("Technical", "Medium", [
        "Export to CSV button spins forever on large reports #{id}",
        "Mobile notifications are delayed by thirty minutes on Android",
        "Search filter returns incomplete results when sorting by date #{id}",
        "File upload fails intermittently for PDFs larger than 5MB",
        "Dark mode UI overlaps text on the settings screen #{id}",
    ]),
    ("Account", "High", [
        "My account was locked after password reset and I cannot sign in",
        "Suspicious login alert from unknown location please secure account #{id}",
        "Two factor authentication code is not arriving on my phone",
        "Admin access accidentally removed cannot manage workspace users #{id}",
        "Locked out of primary account before client demo need urgent unlock",
    ]),
    ("Account", "Low", [
        "How do I change my profile display name and avatar #{id}",
        "Would like to add a secondary recovery email to my profile",
        "Please help me update my notification preferences #{id}",
        "Where do I view my active login sessions in settings",
        "Can I transfer workspace ownership to another team member #{id}",
    ]),
    ("Shipping", "Medium", [
        "Tracking status has not updated for four days on package #{id}",
        "Delivery address needs to be updated before courier dispatch",
        "Package arrived with damaged outer box checking contents #{id}",
        "Estimated delivery date passed and shipment is still in transit",
        "Courier left parcel at wrong gate please confirm delivery #{id}",
    ]),
    ("Feature Request", "Low", [
        "Please add dark theme support for the analytics dashboard #{id}",
        "Would love keyboard shortcuts for faster ticket triage",
        "Can you add Slack integration for weekly summary reports #{id}",
        "Suggestion allow custom tags when filtering customer feedback",
        "Requesting bulk export option for archived tickets #{id}",
    ]),
]

# Edge-case tickets with overlapping keywords to make error analysis realistic
overlapping_tickets = [
    ("Billing", "High", "Cannot access invoice page because login keeps timing out #{id}"),
    ("Account", "High", "Payment failed after changing account owner email address #{id}"),
    ("Technical", "Medium", "Billing PDF download button throws 404 page not found #{id}"),
    ("Feature Request", "Low", "Can you add automatic GST invoice email delivery option #{id}"),
    ("Shipping", "Medium", "Hardware token parcel delayed so two factor login is blocked #{id}"),
]

rows = []
ticket_id = 1000
for _ in range(13):
    for category, priority, phrases in ticket_templates:
        for phrase in phrases:
            ticket_id += 1
            rows.append({"text": phrase.format(id=ticket_id), "category": category, "priority": priority})

for _ in range(4):
    for category, priority, phrase in overlapping_tickets:
        ticket_id += 1
        rows.append({"text": phrase.format(id=ticket_id), "category": category, "priority": priority})

df = pd.DataFrame(rows)

# Clean text (lowercase, trim whitespace) and drop duplicates
df["text_clean"] = df["text"].str.lower().str.strip()
df = df.drop_duplicates(subset=["text_clean"]).reset_index(drop=True)
df.to_csv("tickets.csv", index=False)

print(f"Total clean tickets: {len(df)}")
print("\nCategory balance:\n", df["category"].value_counts())
print("\nPriority balance:\n", df["priority"].value_counts())

# Stratified 70% train / 15% validation / 15% test split
df["strat_key"] = df["category"] + "_" + df["priority"]
train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42, stratify=df["strat_key"])
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["strat_key"])

train_df.to_csv("train.csv", index=False)
val_df.to_csv("val.csv", index=False)
test_df.to_csv("test.csv", index=False)
print(f"\nSplit sizes -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

# Tune ngram_range and regularization C using 3-fold cross-validation
search_space = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "clf__C": [0.5, 1.0, 5.0],
}

def fit_and_evaluate(label_col):
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    grid = GridSearchCV(pipeline, search_space, cv=3, scoring="f1_macro", n_jobs=-1)
    grid.fit(train_df["text_clean"], train_df[label_col])

    best_clf = grid.best_estimator_
    val_preds = best_clf.predict(val_df["text_clean"])
    acc = accuracy_score(val_df[label_col], val_preds)
    f1 = f1_score(val_df[label_col], val_preds, average="macro")

    print(f"\n{label_col.capitalize()}: accuracy {acc:.2f}, macro F1 {f1:.2f} (best: {grid.best_params_})")
    print("Confusion Matrix:\n", confusion_matrix(val_df[label_col], val_preds))
    return best_clf, val_preds

cat_model, cat_val_preds = fit_and_evaluate("category")
prio_model, _ = fit_and_evaluate("priority")

# Save trained baselines to disk using joblib
os.makedirs("models", exist_ok=True)
joblib.dump(cat_model, "models/category_tfidf.joblib")
joblib.dump(prio_model, "models/priority_tfidf.joblib")

# Error analysis: find 10 lowest-confidence tickets on validation set
confidences = cat_model.predict_proba(val_df["text_clean"]).max(axis=1)
val_review = val_df.assign(pred=cat_val_preds, confidence=confidences).sort_values("confidence")

print("\n10 Most Confusing Tickets & Likely Reason:")
for _, row in val_review.head(10).iterrows():
    print(
        f"[{row['confidence']:.2f}] True={row['category']} | Pred={row['pred']} "
        f"| '{row['text']}' -> Guess: Shares keywords across two departments."
    )

# Bonus: Compare character n-grams (3 to 5 chars) against word TF-IDF
char_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
    ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
])
char_pipeline.fit(train_df["text_clean"], train_df["category"])
char_preds = char_pipeline.predict(val_df["text_clean"])
print(
    f"\nBonus Char N-grams Category -> accuracy {accuracy_score(val_df['category'], char_preds):.2f}, "
    f"macro F1 {f1_score(val_df['category'], char_preds, average='macro'):.2f}"
)