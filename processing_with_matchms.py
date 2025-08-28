from matchms import Spectrum
from matchms.similarity import CosineGreedy
import numpy as np

# tolerance – Peaks will be considered a match when <= tolerance apart. Default is 0.1.

# ---------------------------
# 1. Experimental mixture spectra (toy example)
# ---------------------------
exp1 = Spectrum(mz=np.array([180.063, 181.066, 182.068]),
                intensities=np.array([700, 250, 50], dtype=np.float64),
                metadata={"id": "Unknown1"})

exp2 = Spectrum(mz=np.array([195.087, 196.091, 197.093]),
                intensities=np.array([500, 300, 200], dtype=np.float64),
                metadata={"id": "Unknown2"})

experimental_spectra = [exp1, exp2]

# ---------------------------
# 2. Reference library (known compounds)
# ---------------------------
ref1 = Spectrum(mz=np.array([180.063, 181.066, 182.068]),
                intensities=np.array([710, 240, 50], dtype=np.float64),
                metadata={"id": "Glucose"})

ref2 = Spectrum(mz=np.array([195.087, 196.091, 197.093]),
                intensities=np.array([520, 310, 170], dtype=np.float64),
                metadata={"id": "Fructose"})

ref3 = Spectrum(mz=np.array([250.120, 251.124, 252.128]),
                intensities=np.array([800, 150, 50], dtype=np.float64),
                metadata={"id": "Caffeine"})

reference_library = [ref1, ref2, ref3]

# ---------------------------
# 3. Similarity function
# ---------------------------
cosine = CosineGreedy(tolerance=0.01, mz_power=0.0, intensity_power=1.0)

# ---------------------------
# 4. Compare each experimental spectrum to library
# ---------------------------
for exp in experimental_spectra:
    print(f"\nMatches for {exp.metadata['id']}:")
    best_score = 0
    best_match = None
    for ref in reference_library:
        result = cosine.pair(exp, ref)
        score, n_matches = result['score'], result['matches']
        print(f"  vs {ref.metadata['id']}: score={score:.3f}, matched_peaks={n_matches}")
        if score > best_score:
            best_score = score
            best_match = ref.metadata['id']
    print(f"  --> Best match: {best_match} (score={best_score:.3f})")