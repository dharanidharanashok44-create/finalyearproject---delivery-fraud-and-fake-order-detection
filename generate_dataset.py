import pandas as pd
import numpy as np

np.random.seed(42)
N = 5000
records = []

for i in range(1, N + 1):

    # ── Step 1: Generate random feature values ───────────────
    order_value = int(np.random.choice(
        [np.random.randint(500, 5000),
         np.random.randint(5000, 30000),
         np.random.randint(30000, 130000)],
        p=[0.40, 0.35, 0.25]))

    payment_type = int(np.random.choice([0, 1], p=[0.58, 0.42]))
    # 0 = Online, 1 = COD

    cancellation_count = int(np.random.choice(
        [0,1,2,3,4,5,6,7,8,9],
        p=[0.22,0.16,0.14,0.12,0.10,0.09,0.07,0.05,0.03,0.02]))

    order_frequency = int(np.random.randint(1, 21))

    address_repetition = int(np.random.choice([0, 1], p=[0.70, 0.30]))
    # 0 = unique, 1 = shared

    fraud = 0  # default = GENUINE

    # ─────────────────────────────────────────
    # RULE 1: COD + high cancellations (90%)
    if payment_type == 1 and cancellation_count >= 6 and np.random.rand() < 0.9:
        fraud = 1

    # RULE 2: COD + shared address (85%)
    if payment_type == 1 and address_repetition == 1 and np.random.rand() < 0.85:
        fraud = 1

    # RULE 3: Online + shared address + low frequency (80%)
    if payment_type == 0 and address_repetition == 1 and order_frequency <= 2 and np.random.rand() < 0.8:
        fraud = 1

    # ─────────────────────────────────────────
    # RULE 4: High value COD (75%)
    if payment_type == 1 and order_value > 80000 and np.random.rand() < 0.75:
        fraud = 1

    # RULE 5: Very high order frequency (70%)
    if order_frequency >= 15 and np.random.rand() < 0.7:
        fraud = 1

    # RULE 6: Moderate cancels + shared address (80%)
    if cancellation_count >= 4 and address_repetition == 1 and np.random.rand() < 0.8:
        fraud = 1

    records.append({
        'user_id': i,
        'order_value': order_value,
        'payment_type': payment_type,
        'cancellation_count': cancellation_count,
        'order_frequency': order_frequency,
        'address_repetition': address_repetition,
        'fraud_label': fraud
    })

# ── Step 3: Save dataset ─────────────────────
df = pd.DataFrame(records)
df.to_csv('fraud_datasetaddingnew.csv', index=False)

# ── Summary Output ───────────────────────────
print("=" * 50)
print("   DATASET GENERATION COMPLETE")
print("=" * 50)

print(f"\nTotal records  : {len(df)}")
print(f"Genuine orders : {(df['fraud_label'] == 0).sum()}")
print(f"Fraud orders   : {(df['fraud_label'] == 1).sum()}")
print(f"Fraud rate     : {(df['fraud_label'] == 1).mean()*100:.1f}%")

print("\nfraud_dataset.csv saved successfully!")