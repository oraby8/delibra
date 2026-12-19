"""Check the locked environment against reviewed open-source license metadata."""

import json
import subprocess

allowed = {
    "BSD-3-Clause",
    "Apache-2.0 OR BSD-2-Clause",
    "MPL-2.0 AND MIT",
    "Apache 2.0; Apache Software License",
    "MIT",
    "PSF-2.0",
    "MPL-2.0 AND (Apache-2.0 OR MIT)",
    "Apache-2.0 AND CNRI-Python",
    "MPL-2.0; Mozilla Public License 2.0 (MPL 2.0)",
    "BSD-2-Clause",
    "MIT; MIT License",
    "MIT License",
    "Apache Software License; Apache-2.0",
}
rows = json.loads(
    subprocess.check_output(["pip-licenses", "--with-system", "--format=json"])
)
for row in rows:
    if row["Name"] == "delibra":
        continue
    license_name = row["License"]
    if license_name.startswith("MIT License\n"):
        license_name = "MIT"
    if license_name not in allowed:
        raise SystemExit(f"Review license metadata: {row}")
    print(row["Name"], row["Version"], license_name, sep="\t")
