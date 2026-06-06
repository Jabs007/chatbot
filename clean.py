import json
import re
from pathlib import Path

deptry_output = Path("deptry_output.json")
requirements = Path("requirements.txt")

# Load deptry JSON results
with open(deptry_output) as f:
    data = json.load(f)

# Extract all unused dependency names (DEP002)
unused = {
    issue["module"].lower()
    for issue in data
    if issue.get("error", {}).get("code") == "DEP002"
}

print(f"Found {len(unused)} unused dependencies:\n")
for pkg in sorted(unused):
    print(pkg)

# Backup
backup_path = requirements.with_suffix(".bak")
requirements.replace(backup_path)
print(f"\nBackup saved to: {backup_path}")

# Clean up requirements.txt
cleaned_lines = []
pattern = re.compile(r"^\s*([A-Za-z0-9_.\-]+)")

with open(backup_path) as f:
    for line in f:
        match = pattern.match(line)
        if not match:
            cleaned_lines.append(line)
            continue
        pkg_name = match.group(1).lower()
        if pkg_name not in unused:
            cleaned_lines.append(line)

with open(requirements, "w") as f:
    f.writelines(cleaned_lines)

print(f"\n✅ Cleaned requirements.txt written. Removed {len(unused)} unused packages.")
