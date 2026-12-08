#!/usr/bin/env bash
# Download CAPTURE-24, ArWISE (large + V3), PPG-DaLiA, WESAD, MHEALTH.
# Edit paths/credentials as needed for your environment.

set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data}"
mkdir -p "${DATA_ROOT}"

echo "→ CAPTURE-24 (CC BY 4.0)"
mkdir -p "${DATA_ROOT}/capture24"
echo "   manual: https://github.com/OxWearables/capture24"

echo "→ ArWISE large (Dryad)"
mkdir -p "${DATA_ROOT}/arwise/large"
echo "   manual: https://datadryad.org/landing/show?id=doi:10.5061/dryad.jdfn2z3nm"

echo "→ ArWISE V3 (Zenodo)"
mkdir -p "${DATA_ROOT}/arwise/v3"
echo "   manual: https://zenodo.org/records/15803341"

echo "→ PPG-DaLiA / WESAD / MHEALTH (UCI)"
mkdir -p "${DATA_ROOT}/ppgdalia" "${DATA_ROOT}/wesad" "${DATA_ROOT}/mhealth"
echo "   manual: UCI ML Repository"

echo "All paths created. Populate the directories per source instructions."
