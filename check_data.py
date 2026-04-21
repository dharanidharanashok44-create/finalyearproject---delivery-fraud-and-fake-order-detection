import pandas as pd

df = pd.read_csv("fraud_dataset.csv")

print("Fraud label counts:")
print(df['fraud_label'].value_counts())
print()

print("FRAUD orders - average values:")
fraud = df[df['fraud_label'] == 1]
print(f"  order_value avg        : {fraud['order_value'].mean():.0f}")
print(f"  payment_type avg       : {fraud['payment_type'].mean():.2f}")
print(f"  cancellation_count avg : {fraud['cancellation_count'].mean():.2f}")
print(f"  order_frequency avg    : {fraud['order_frequency'].mean():.2f}")
print(f"  address_repetition avg : {fraud['address_repetition'].mean():.2f}")
print()

print("GENUINE orders - average values:")
genuine = df[df['fraud_label'] == 0]
print(f"  order_value avg        : {genuine['order_value'].mean():.0f}")
print(f"  payment_type avg       : {genuine['payment_type'].mean():.2f}")
print(f"  cancellation_count avg : {genuine['cancellation_count'].mean():.2f}")
print(f"  order_frequency avg    : {genuine['order_frequency'].mean():.2f}")
print(f"  address_repetition avg : {genuine['address_repetition'].mean():.2f}")
print()

print("Sample FRAUD rows:")
print(fraud[['order_value','payment_type','cancellation_count',
             'order_frequency','address_repetition','fraud_label']].head(10))
