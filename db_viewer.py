import sqlite3
import pandas as pd

conn = sqlite3.connect("faces.db")

faces = pd.read_sql_query("SELECT * FROM faces", conn)

conn.close()

print("\n=== Primele 10 înregistrări ===")
print(faces.head(10))

print("\n=== Statistici ===")
print(f"Număr persoane detectate: {faces['id'].nunique()}")

if "gender" in faces.columns:
    print("\nDistribuția pe gen:")
    print(faces["gender"].value_counts())

if "age" in faces.columns:
    print(f"\nVârsta medie: {faces['age'].mean():.2f} ani")
