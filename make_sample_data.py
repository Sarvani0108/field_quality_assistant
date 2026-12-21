from fqa.synthetic import generate
df = generate()
df.to_csv("data/sample/complaints_sample.csv", index=False)
print(f"wrote {len(df)} synthetic rows -> data/sample/complaints_sample.csv")
