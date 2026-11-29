import re, sys, collections
src = open(sys.argv[1], encoding="utf-8").read()

# Literale und Kommentare maskieren
lits = []
def stash(m):
    lits.append(m.group(0)); return f"\x00{len(lits)-1}\x00"
body = re.sub(r'"(?:[^"\\]|\\.)*"', stash, src)
body = re.sub(r'#[^\n]*', '', body)

errs = []
# Klammerbilanz
for op, cl in [("(", ")"), ("[", "]")]:
    if body.count(op) != body.count(cl):
        errs.append(f"Klammern unbalanciert: {op}{cl} -> {body.count(op)} vs {body.count(cl)}")

# Statements
stmts = [s.strip() for s in re.split(r'\.\s*(?=\n|$)', body) if s.strip()]
subjects, used = set(), collections.Counter()
for s in stmts:
    if s.startswith("@prefix") or s.startswith("@base"):
        continue
    toks = s.split()
    if toks and toks[0].startswith(":"):
        subjects.add(toks[0])
    for t in re.findall(r'(?<![\w"])(:[A-Za-z_][A-Za-z0-9_]*)', s):
        used[t] += 1

known_prefixes = set(re.findall(r'@prefix\s+([A-Za-z]*):', src)) | {""}
for p in set(re.findall(r'(?<![\w:"<])([A-Za-z][A-Za-z0-9]*):(?=[A-Za-z_])', body)):
    if p not in known_prefixes:
        errs.append(f"Praefix nicht deklariert: {p}:")

undef = sorted(t for t in used if t not in subjects)
print(f"Statements:        {len(stmts)}")
print(f"Subjekte (:Name):  {len(subjects)}")
print(f"Klassen:           {len(re.findall(r'a owl:Class', body))}")
print(f"ObjectProperties:  {len(re.findall(r'a owl:ObjectProperty', body))}")
print(f"DatatypeProperties:{len(re.findall(r'a owl:DatatypeProperty', body))}")
print(f"subClassOf-Kanten: {len(re.findall(r'rdfs:subClassOf', body))}")
print()
if errs:
    print("FEHLER:"); [print("  -", e) for e in errs]
else:
    print("Syntaxpruefung (Klammern, Praefixe): ok")
print()
print("Verwendet, aber nirgends als Subjekt definiert:")
print("  " + ("\n  ".join(undef) if undef else "(keine)"))
