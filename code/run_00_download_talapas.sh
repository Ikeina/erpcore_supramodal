#!/bin/bash
# Download the full ERP CORE BIDS-Compatible Raw Files (OSF component 9f5w7,
# 40 subjects, all tasks) onto Talapas, with the download log the frozen
# preregistration requires (items 7, 8, 22).
#
# Run on a Talapas login or data-transfer node:
#   bash run_00_download_talapas.sh /projects/<YOURPIRG>/erpcore
set -euo pipefail
DEST="${1:?usage: run_00_download_talapas.sh <destination dir>}"
mkdir -p "$DEST" && cd "$DEST"

python -m pip install --user -q osfclient

echo "[$(date -Is)] cloning OSF component 9f5w7 (BIDS-Compatible Raw Files)"
osf -p 9f5w7 clone .
# osfclient lays files under 9f5w7/osfstorage/ERP_CORE_BIDS_Raw_Files
SRC="$(find . -maxdepth 3 -type d -name 'ERP_CORE_BIDS_Raw_Files' | head -1)"
[ -n "$SRC" ] || { echo "ERP_CORE_BIDS_Raw_Files not found"; exit 1; }
mv "$SRC" ./ERP_CORE_BIDS_Raw_Files 2>/dev/null || true

LOG=download_log.csv
echo "file,sha256,bytes" > "$LOG"
find ERP_CORE_BIDS_Raw_Files -type f -print0 | sort -z | \
  while IFS= read -r -d '' f; do
    printf '%s,%s,%s\n' "$f" "$(sha256sum "$f" | cut -d' ' -f1)" \
      "$(stat -c%s "$f")" >> "$LOG"
  done

cat > DOWNLOAD_PROVENANCE.txt <<EOF
dataset: ERP CORE, BIDS-Compatible Raw Files
source: https://osf.io/9f5w7/ (component of https://osf.io/thsqg/, doi 10.18115/D5JW4R)
license: CC BY-SA 4.0 (per erpinfo.org)
downloaded: $(date -Is) on $(hostname)
tool: osfclient ($(osf --version 2>/dev/null || echo unknown))
subjects: $(ls -d ERP_CORE_BIDS_Raw_Files/sub-* | wc -l)
files: $(($(wc -l < "$LOG") - 1)), checksums in download_log.csv
preregistration: frozen before this download (items 7, 8, 22)
EOF
cat DOWNLOAD_PROVENANCE.txt
echo "Commit download_log.csv and DOWNLOAD_PROVENANCE.txt to the analysis repo."
