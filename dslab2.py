import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


file_path = r"C:\Users\patil\Downloads\Automobile - Automobile.csv"
df = pd.read_csv(file_path)


df = df.drop(columns=["horsepower"])


df_imputed = df.copy()
for col in df_imputed.select_dtypes(include=["float64", "int64"]).columns:
    median_val = df_imputed[col].median()
    df_imputed[col].fillna(median_val, inplace=True)


df_imputed.to_csv("Automobile_Cleaned.csv", index=False)


numeric_cols = df_imputed.select_dtypes(include=["float64", "int64"]).columns
minmax_scaler = MinMaxScaler()
df_minmax = df_imputed.copy()
df_minmax[numeric_cols] = minmax_scaler.fit_transform(df_minmax[numeric_cols])
df_minmax.to_csv("Automobile_MinMax.csv", index=False)


standard_scaler = StandardScaler()
df_standard = df_imputed.copy()
df_standard[numeric_cols] = standard_scaler.fit_transform(df_standard[numeric_cols])
df_standard.to_csv("Automobile_Standard.csv", index=False)

print("Files saved successfully:")
print(" - Automobile_Cleaned.csv")
print(" - Automobile_MinMax.csv")
print(" - Automobile_Standard.csv")
