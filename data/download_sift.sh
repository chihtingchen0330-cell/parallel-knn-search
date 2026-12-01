# Download SIFT1M: 1M x 128-d base, 10k queries, exact top-100 ground truth.
# Source: TEXMEX corpus, http://corpus-texmex.irisa.fr/
# Files go to data/sift/ (ignored by git, ~500 MB unpacked).
set -euo pipefail
cd "$(dirname "$0")"

if [[ -f sift/sift_base.fvecs ]]; then
    echo "SIFT1M already in data/sift/"
    exit 0
fi

URL=ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
echo "Downloading $URL ..."
curl -fL -o sift.tar.gz "$URL"
tar -xzf sift.tar.gz
rm sift.tar.gz
ls -lh sift/