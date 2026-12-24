import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

POLICIES_PATH = Path("data/policies.json")

DEFAULT_POLICIES = [
    {
        "policy_id": "POL-REFUND-01",
        "title": "Standard Refund & Late Delivery Policy",
        "intents": ["get_refund", "track_refund", "delivery_period"],
        "text": (
            "Customers are eligible for a full refund if an order has not been delivered within "
            "10 business days of the estimated delivery date, or if an item arrives damaged. "
            "Refunds are processed back to the original payment method within 5 to 7 business days."
        ),
    },
    {
        "policy_id": "POL-CANCEL-02",
        "title": "Order Cancellation & Fee Policy",
        "intents": ["cancel_order", "check_cancellation_fee"],
        "text": (
            "Orders can be canceled free of charge within 2 hours of placement or anytime before "
            "shipment dispatch. Once shipped, cancellation is not possible and the customer must "
            "request a return or refund upon delivery."
        ),
    },
    {
        "policy_id": "POL-CHURN-03",
        "title": "Account Deletion & Retention Escalation Policy",
        "intents": ["delete_account", "complaint", "contact_human_agent"],
        "text": (
            "If a customer requests account deletion due to a service failure or unresolved order "
            "issue, the agent must acknowledge the frustration, open a Priority Retention Ticket "
            "within 24 hours, and offer an expedited resolution before confirming permanent deletion."
        ),
    },
    {
        "policy_id": "POL-PAY-04",
        "title": "Payment Failure & Duplicate Charge Policy",
        "intents": ["payment_issue", "check_payment_methods"],
        "text": (
            "For declined cards or duplicate charges, agents must verify the transaction ID in "
            "the billing portal. Pending duplicate authorizations automatically drop within 3 to 5 "
            "business days; settled duplicate charges are refunded immediately upon verification."
        ),
    },
    {
        "policy_id": "POL-SHIP-05",
        "title": "Shipping Address Update Policy",
        "intents": ["change_shipping_address", "set_up_shipping_address", "track_order"],
        "text": (
            "Shipping addresses can be modified only before the carrier generates a shipping label. "
            "After dispatch, agents can submit a carrier intercept request, which is not guaranteed."
        ),
    },
    {
        "policy_id": "POL-ACC-06",
        "title": "Account Access & Security Recovery Policy",
        "intents": ["recover_password", "registration_problems", "switch_account"],
        "text": (
            "Suspected unauthorized access or login lockouts require identity verification via "
            "registered email or SMS OTP before issuing a password reset link. Never share account "
            "details prior to verification."
        ),
    },
    {
        "policy_id": "POL-INV-07",
        "title": "Invoice & Billing Documentation Policy",
        "intents": ["get_invoice", "check_invoice"],
        "text": (
            "Itemized PDF invoices are available in the Order History dashboard immediately after "
            "payment capture and can be re-sent to the registered email address on request."
        ),
    },
]


def ensure_policies() -> list[dict]:
    if not POLICIES_PATH.exists():
        POLICIES_PATH.parent.mkdir(parents=True, exist_ok=True)
        POLICIES_PATH.write_text(json.dumps(DEFAULT_POLICIES, indent=2), encoding="utf-8")
    return json.loads(POLICIES_PATH.read_text(encoding="utf-8"))


def retrieve_policies(analyzed_transcript: dict, top_k: int = 3) -> list[dict]:
    """Retrieve top-k support policies using TF-IDF cosine similarity over customer turns + intents."""
    policies = ensure_policies()

    cust_turns = [s for s in analyzed_transcript["segments"] if s.get("speaker") == "customer"]
    if not cust_turns:
        return []

    # Combine customer text + predicted intents as the retrieval query
    query_parts = []
    for t in cust_turns:
        query_parts.append(t["text"])
        if "nlp" in t:
            query_parts.append(t["nlp"]["intent"].replace("_", " "))
    query = " ".join(query_parts)

    corpus = [
        f"{p['title']} {' '.join(p['intents']).replace('_', ' ')} {p['text']}"
        for p in policies
    ]

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(corpus + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()

    ranked_idx = scores.argsort()[::-1][:top_k]
    results = []
    for idx in ranked_idx:
        if scores[idx] <= 0.0:
            continue
        results.append({
            "policy_id": policies[idx]["policy_id"],
            "title": policies[idx]["title"],
            "text": policies[idx]["text"],
            "score": round(float(scores[idx]), 3),
        })
    return results


if __name__ == "__main__":
    data = json.loads(Path("data/transcripts/sample_call_multi_analyzed.json").read_text(encoding="utf-8"))
    hits = retrieve_policies(data, top_k=3)
    print(f"Retrieved {len(hits)} policies:")
    for h in hits:
        print(f"  [{h['policy_id']}] (score={h['score']}) {h['title']}")