
import pandas as pd
import numpy as np
import random
from faker import Faker

fake = Faker()

# Legal document categories
DOCUMENT_TYPES = [
    "Contract",
    "Email",
    "Court Filing",
    "Financial Record",
    "Legal Notice",
    "Evidence"
]

CONFIDENTIALITY_LEVELS = [
    "Low",
    "Medium",
    "High"
]

# Legal keywords based on document type
LEGAL_KEYWORDS = {
    "Contract": [
        "agreement", "obligation", "signature",
        "payment", "liability"
    ],
    "Email": [
        "discussion", "approval", "client",
        "negotiation", "communication"
    ],
    "Court Filing": [
        "lawsuit", "petition", "judgment",
        "hearing", "court"
    ],
    "Financial Record": [
        "invoice", "transaction", "payment",
        "account", "audit"
    ],
    "Legal Notice": [
        "notice", "claim", "dispute",
        "compliance", "legal action"
    ],
    "Evidence": [
        "proof", "witness", "exhibit",
        "statement", "investigation"
    ]
}

# Case-related probabilities
CASE_PROBABILITIES = {
    "Contract": 0.85,
    "Email": 0.65,
    "Court Filing": 0.95,
    "Financial Record": 0.75,
    "Legal Notice": 0.90,
    "Evidence": 0.95
}


def generate_synthetic_data(number):

    number = int(number)

    if number < 1 or number > 1000:
        raise ValueError(
            "Number of records must be between 1 and 1000."
        )

    records = []

    for i in range(number):

        # Select document type
        doc_type = random.choice(DOCUMENT_TYPES)

        # Generate case-related status
        is_case_related = (
            np.random.random() <
            CASE_PROBABILITIES[doc_type]
        )

        # Generate privilege status
        is_privileged = (
            doc_type == "Email"
            and random.random() < 0.25
        )

        # Generate legal keywords
        keywords = random.sample(
            LEGAL_KEYWORDS[doc_type], 3
        )

        # Calculate relevance score
        score = 0

        if is_case_related:
            score += 2

        if doc_type in [
            "Court Filing",
            "Evidence",
            "Legal Notice"
        ]:
            score += 2

        if doc_type in [
            "Contract",
            "Financial Record"
        ]:
            score += 1

        if is_privileged:
            score -= 1

        # Generate classification
        classification = (
            "Relevant" if score >= 2
            else "Not Relevant"
        )

        # Create metadata record
        record = {
            "Document_ID": f"DOC{i+1:04d}",
            "Document_Type": doc_type,
            "Sender": fake.email(),
            "Recipient": fake.email(),
            "Date": fake.date_between(
                start_date="-3y",
                end_date="today"
            ),
            "Confidentiality": random.choice(
                CONFIDENTIALITY_LEVELS
            ),
            "Keywords": ", ".join(keywords),
            "File_Size_KB": random.randint(50, 5000),
            "Case_Related": is_case_related,
            "Privilege_Flag": is_privileged,
            "Classification": classification
        }

        records.append(record)

    # Convert records into DataFrame
    df = pd.DataFrame(records)

    return df


def get_dataset_summary(df):

    return {
        "total_records": len(df),
        "relevant": int(
            (df["Classification"] == "Relevant").sum()
        ),
        "not_relevant": int(
            (df["Classification"] == "Not Relevant").sum()
        ),
        "document_types": df["Document_Type"].value_counts().to_dict()
    }


if __name__ == "__main__":

    df = generate_synthetic_data(100)

    print("DiscoSynth AI")
    print("Synthetic Data Generated Successfully!")

    print("\nDataset Shape:", df.shape)

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nDataset Summary:")
    print(get_dataset_summary(df))

    df.to_csv(
        "synthetic_legal_metadata.csv",
        index=False
    )

    print("\nCSV file saved successfully!")
