import kenlm

print("KenLM attributes:", [a for a in dir(kenlm) if not a.startswith("__")])
