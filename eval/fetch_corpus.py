"""
Download the benchmark PDFs into eval/corpus/pdf/ (git-ignored, ~12 MB).

US government publications: public, stable, and overlapping enough in topic to
confuse weak retrieval. Checksums are pinned because the questions quote exact text.

    python eval/fetch_corpus.py
"""

import hashlib
import os
import urllib.request

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus", "pdf")
NIST = "https://nvlpubs.nist.gov/nistpubs/"
IRS = "https://www.irs.gov/pub/irs-prior/"

FILES = {
    NIST + "ai/NIST.AI.100-1.pdf": "7576edb531d9848825814ee88e28b1795d3a84b435b4b797d3670eafdc4a89f1",
    NIST + "CSWP/NIST.CSWP.29.pdf": "3c31f46fee98cac0c4323453e5109291a213b4de7fef8c058af9bf67f717433c",
    NIST + "SpecialPublications/NIST.SP.800-207.pdf": "0290d6ece24874287316f4bf430fef770aa4ec08a2227c8f2c1e5b2ff975e03d",
    NIST + "SpecialPublications/NIST.SP.800-61r2.pdf": "b1c5ead0632dcfb979c59d8c462b094ad2465ddaf62d5c246289d6d9b4419df1",
    NIST + "SpecialPublications/NIST.SP.800-63b.pdf": "ccfce7510a1267933f912d023306c6e7d485f21be63d271108b61aad6139127e",
    NIST + "SpecialPublications/NIST.SP.800-88r1.pdf": "acd2315cb1823d51db93b180d898fabfdf5e964e3fcb41cf44d14b4c3ec8c5c4",
    IRS + "p463--2024.pdf": "5c8bbbc377116174a94885935249ff090bb976cb9804b0e300e75256c6afe562",
    IRS + "p501--2024.pdf": "e94ffe4312d220792b11a7dfe092f9daf782b797a6591f90b521b2a9aa9eb352",
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    os.makedirs(DEST, exist_ok=True)
    for url, digest in FILES.items():
        path = os.path.join(DEST, url.rsplit("/", 1)[1])
        if not (os.path.exists(path) and sha256(path) == digest):
            print("fetching", url)
            urllib.request.urlretrieve(url, path)
        if sha256(path) != digest:
            raise SystemExit(f"{path}: checksum mismatch. The publisher changed the file.")
    print(f"{len(FILES)} PDFs ready in {DEST}")


if __name__ == "__main__":
    main()
