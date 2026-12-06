"""
doc_checker_engine.py
=====================
Engine pemeriksa dokumen/jurnal untuk dipakai di aplikasi Streamlit.

Tiga modul utama:
  1. SimilarityEngine   -> kemiripan teks terhadap korpus (shingling n-gram, TF-IDF,
                           deteksi parafrase ringan, opsional semantic embedding)
  2. AIStyleAnalyzer    -> indikator gaya tulisan mirip-AI (burstiness, repetisi,
                           transisi, opsional perplexity, + classifier yang bisa dilatih)
  3. CitationChecker    -> cek konsistensi sitasi di teks vs daftar pustaka + validasi DOI

CATATAN PENTING
  * Ini BUKAN Turnitin. Kemiripan hanya dihitung terhadap korpus yang Anda berikan
    (atau sumber terbuka Crossref/OpenAlex lewat OpenSourceSearcher).
  * Skor AI-style hanya indikator kasar, bukan bukti. Jangan dipakai sebagai
    satu-satunya dasar keputusan.

Dependensi minimal (pip install):
    numpy scikit-learn pandas
Opsional:
    python-docx pypdf requests          # baca .docx/.pdf, akses Crossref/OpenAlex
    sentence-transformers               # deteksi parafrase semantik
    torch transformers                  # perplexity model bahasa

Contoh pemakaian cepat:
    from doc_checker_engine import DocumentChecker
    checker = DocumentChecker()
    checker.add_corpus_document("jurnal_A", teks_jurnal_a)
    report = checker.run(teks_naskah)
    print(report.summary())
"""

from __future__ import annotations

import hashlib
import html
import io
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # pandas opsional untuk helper tabel
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Utilitas teks
# ---------------------------------------------------------------------------

STOPWORDS = set(
    """a an the of and or to in on for with by at from as is are was were be been this that
    these those it its which who whom not no but if then than so such can could may might
    will would shall should do does did have has had we our you your they their he she his her
    yang dan di ke dari untuk dengan pada adalah ini itu atau juga dalam oleh sebagai akan
    dapat tidak ada para serta bagi karena sehingga agar telah sudah lebih namun tetapi
    suatu sebuah setiap antara terhadap""".split()
)

TRANSITIONS = [
    "moreover", "furthermore", "additionally", "in addition", "however", "therefore",
    "thus", "consequently", "in conclusion", "overall", "notably", "importantly",
    "in summary", "it is important to note", "plays a crucial role", "delve",
    "selain itu", "oleh karena itu", "dengan demikian", "namun demikian", "berdasarkan hal tersebut",
    "secara keseluruhan", "penting untuk dicatat", "dapat disimpulkan", "di sisi lain",
    "lebih lanjut", "pada dasarnya", "perlu diketahui",
]

REF_HEADINGS = re.compile(
    r"^\s*(daftar\s+pustaka|daftar\s+referensi|referensi|references|bibliography|literature\s+cited)\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def normalize(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> List[Tuple[str, int, int]]:
    """Pisahkan kalimat; kembalikan (kalimat, start_char, end_char)."""
    out: List[Tuple[str, int, int]] = []
    pattern = re.compile(r"[^.!?\n]+(?:[.!?]+(?=\s|$)|(?=\n)|$)", re.UNICODE)
    for m in pattern.finditer(text):
        s = m.group(0).strip()
        if s:
            start = m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
            out.append((s, start, start + len(s)))
    return out


def tokenize(text: str, keep_stop: bool = True) -> List[str]:
    toks = re.findall(r"[a-zA-Z0-9\u00C0-\u024F]+", text.lower())
    if not keep_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


def strip_references(text: str) -> Tuple[str, str]:
    """Pisahkan badan teks dan bagian daftar pustaka (jika ada)."""
    matches = list(REF_HEADINGS.finditer(text))
    if not matches:
        return text, ""
    m = matches[-1]
    return text[: m.start()], text[m.end():]


def remove_quotes(text: str) -> str:
    """Ganti teks dalam tanda kutip dengan spasi (panjang karakter tetap)."""
    def blank(m):
        return " " * len(m.group(0))
    return re.sub(r"[\"“”][^\"“”]{10,}[\"“”]", blank, text)


def extract_text(data: bytes, filename: str) -> str:
    """Ekstrak teks dari .txt/.docx/.pdf (bytes dari st.file_uploader)."""
    name = filename.lower()
    if name.endswith(".docx"):
        import docx  # python-docx
        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" ".join(c.text for c in row.cells))
        return normalize("\n".join(parts))
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return normalize("\n".join((pg.extract_text() or "") for pg in reader.pages))
    for enc in ("utf-8", "latin-1"):
        try:
            return normalize(data.decode(enc))
        except UnicodeDecodeError:
            continue
    return ""


# ---------------------------------------------------------------------------
# Struktur hasil
# ---------------------------------------------------------------------------

@dataclass
class SentenceMatch:
    sentence: str
    start: int
    end: int
    source: str
    score: float
    kind: str  # "exact" | "paraphrase" | "semantic"
    source_sentence: str = ""


@dataclass
class SimilarityResult:
    overall_pct: float = 0.0
    exact_pct: float = 0.0
    paraphrase_pct: float = 0.0
    doc_cosine: Dict[str, float] = field(default_factory=dict)
    by_source: Dict[str, float] = field(default_factory=dict)
    matches: List[SentenceMatch] = field(default_factory=list)
    words_checked: int = 0


@dataclass
class AIStyleResult:
    score: float = 0.0
    label: str = ""
    features: Dict[str, float] = field(default_factory=dict)
    components: Dict[str, float] = field(default_factory=dict)
    paragraphs: List[Dict] = field(default_factory=list)
    classifier_prob: Optional[float] = None
    perplexity: Optional[float] = None
    note: str = (
        "Skor ini hanya indikator gaya tulisan, bukan bukti penggunaan AI. "
        "Tulisan akademik formal sering salah ditandai."
    )


@dataclass
class CitationResult:
    style: str = ""
    n_in_text: int = 0
    n_references: int = 0
    uncited_in_text: List[str] = field(default_factory=list)   # dikutip tapi tidak ada di daftar pustaka
    unused_references: List[str] = field(default_factory=list)  # ada di daftar pustaka tapi tidak dikutip
    refs_without_year: List[str] = field(default_factory=list)
    dois: List[str] = field(default_factory=list)
    doi_status: Dict[str, str] = field(default_factory=dict)
    issues: List[str] = field(default_factory=list)


@dataclass
class CheckReport:
    similarity: SimilarityResult
    ai_style: AIStyleResult
    citations: CitationResult
    text: str = ""

    def summary(self) -> str:
        s, a, c = self.similarity, self.ai_style, self.citations
        return (
            f"Kemiripan total   : {s.overall_pct:.1f}% (identik {s.exact_pct:.1f}%, parafrase {s.paraphrase_pct:.1f}%)\n"
            f"Indikator gaya AI : {a.score*100:.0f}/100 ({a.label})\n"
            f"Sitasi            : {c.n_in_text} di teks, {c.n_references} di daftar pustaka, "
            f"{len(c.uncited_in_text)} tidak ada di pustaka, {len(c.unused_references)} tidak dikutip"
        )

    def to_dict(self) -> Dict:
        return {"similarity": asdict(self.similarity), "ai_style": asdict(self.ai_style),
                "citations": asdict(self.citations)}

    def matches_df(self):
        if pd is None:
            raise RuntimeError("pandas belum terpasang")
        return pd.DataFrame([asdict(m) for m in self.similarity.matches])

    def highlighted_html(self) -> str:
        return highlight_html(self.text, self.similarity.matches)


def highlight_html(text: str, matches: Sequence[SentenceMatch]) -> str:
    """HTML dengan sorotan: merah = identik, oranye = parafrase, ungu = semantik."""
    colors = {"exact": "#ffb3b3", "paraphrase": "#ffd9a0", "semantic": "#d9c2ff"}
    spans = sorted(matches, key=lambda m: m.start)
    out, pos = [], 0
    for m in spans:
        if m.start < pos:
            continue
        out.append(html.escape(text[pos:m.start]))
        tip = html.escape(f"{m.source} ({m.score*100:.0f}%, {m.kind})")
        out.append(f'<mark style="background:{colors.get(m.kind, "#ffe")}" title="{tip}">'
                   f"{html.escape(text[m.start:m.end])}</mark>")
        pos = m.end
    out.append(html.escape(text[pos:]))
    return '<div style="white-space:pre-wrap;line-height:1.6">' + "".join(out) + "</div>"


# ---------------------------------------------------------------------------
# 1. Kemiripan teks
# ---------------------------------------------------------------------------

def _h(s: str) -> int:
    return int.from_bytes(hashlib.md5(s.encode("utf-8")).digest()[:8], "big")


class SimilarityEngine:
    """
    Kemiripan teks terhadap korpus lokal.

    Lapisan deteksi:
      - exact     : containment shingle kata (k-gram) per kalimat >= exact_threshold
      - paraphrase: cosine TF-IDF karakter n-gram per kalimat >= para_threshold
      - semantic  : (opsional) cosine embedding kalimat >= semantic_threshold
    """

    def __init__(self, shingle_size: int = 5, exact_threshold: float = 0.55,
                 para_threshold: float = 0.80, semantic_threshold: float = 0.88,
                 min_words: int = 7, use_semantic: bool = False,
                 semantic_model: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        self.k = shingle_size
        self.exact_threshold = exact_threshold
        self.para_threshold = para_threshold
        self.semantic_threshold = semantic_threshold
        self.min_words = min_words
        self.use_semantic = use_semantic
        self.semantic_model_name = semantic_model
        self._st_model = None
        self.docs: Dict[str, str] = {}
        self._sent_cache: Dict[str, List[Tuple[str, int, int]]] = {}
        self._index: Dict[int, set] = defaultdict(set)  # hash shingle -> {doc_id}
        self._doc_shingles: Dict[str, set] = {}

    # ---- korpus ----
    def add_document(self, doc_id: str, text: str, exclude_references: bool = True):
        text = normalize(text)
        if exclude_references:
            text, _ = strip_references(text)
        self.docs[doc_id] = text
        self._sent_cache[doc_id] = split_sentences(text)
        sh = self._shingles(tokenize(text))
        self._doc_shingles[doc_id] = sh
        for h in sh:
            self._index[h].add(doc_id)

    def clear(self):
        self.docs.clear(); self._sent_cache.clear(); self._index.clear(); self._doc_shingles.clear()

    def _shingles(self, toks: List[str]) -> set:
        if len(toks) < self.k:
            return {_h(" ".join(toks))} if toks else set()
        return {_h(" ".join(toks[i:i + self.k])) for i in range(len(toks) - self.k + 1)}

    # ---- pemeriksaan ----
    def check(self, text: str, exclude_references: bool = True,
              exclude_quotes: bool = True) -> SimilarityResult:
        text = normalize(text)
        body = strip_references(text)[0] if exclude_references else text
        scan = remove_quotes(body) if exclude_quotes else body
        res = SimilarityResult()
        sents = [s for s in split_sentences(scan) if len(tokenize(s[0])) >= self.min_words]
        res.words_checked = sum(len(tokenize(s[0])) for s in split_sentences(body))
        if not self.docs or not sents:
            return res

        # (a) cosine TF-IDF tingkat dokumen
        res.doc_cosine = self._doc_level_cosine(body)

        flagged: Dict[int, SentenceMatch] = {}

        # (b) exact via shingle containment
        for i, (s, a, b) in enumerate(sents):
            sh = self._shingles(tokenize(s))
            if not sh:
                continue
            hit: Counter = Counter()
            for h in sh:
                for d in self._index.get(h, ()):
                    hit[d] += 1
            if not hit:
                continue
            doc, cnt = hit.most_common(1)[0]
            containment = cnt / len(sh)
            if containment >= self.exact_threshold:
                flagged[i] = SentenceMatch(s, a, b, doc, round(containment, 3), "exact",
                                           self._best_source_sentence(s, doc))

        # (c) parafrase via char n-gram TF-IDF
        remaining = [i for i in range(len(sents)) if i not in flagged]
        if remaining:
            for i, m in self._paraphrase_pass([sents[i] for i in remaining]).items():
                flagged[remaining[i]] = m

        # (d) semantik (opsional)
        if self.use_semantic:
            remaining = [i for i in range(len(sents)) if i not in flagged]
            if remaining:
                for i, m in self._semantic_pass([sents[i] for i in remaining]).items():
                    flagged[remaining[i]] = m

        res.matches = sorted(flagged.values(), key=lambda m: m.start)
        total_w = max(1, sum(len(tokenize(s[0])) for s in sents))
        by_kind, by_src = Counter(), Counter()
        for m in res.matches:
            w = len(tokenize(m.sentence))
            by_kind["exact" if m.kind == "exact" else "para"] += w
            by_src[m.source] += w
        res.exact_pct = 100 * by_kind["exact"] / total_w
        res.paraphrase_pct = 100 * by_kind["para"] / total_w
        res.overall_pct = res.exact_pct + res.paraphrase_pct
        res.by_source = {k: round(100 * v / total_w, 2) for k, v in by_src.most_common()}
        return res

    # ---- internal ----
    def _doc_level_cosine(self, text: str) -> Dict[str, float]:
        ids = list(self.docs)
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words=list(STOPWORDS))
        try:
            X = vec.fit_transform([self.docs[i] for i in ids] + [text])
        except ValueError:
            return {}
        sims = cosine_similarity(X[-1], X[:-1]).ravel()
        return {i: round(float(s), 4) for i, s in sorted(zip(ids, sims), key=lambda t: -t[1])}

    def _corpus_sentences(self) -> List[Tuple[str, str]]:
        out = []
        for d, sents in self._sent_cache.items():
            for s, _, _ in sents:
                if len(tokenize(s)) >= self.min_words:
                    out.append((d, s))
        return out

    def _best_source_sentence(self, sentence: str, doc: str) -> str:
        toks = set(tokenize(sentence))
        best, best_ov = "", 0.0
        for s, _, _ in self._sent_cache.get(doc, []):
            t = set(tokenize(s))
            if not t:
                continue
            ov = len(toks & t) / len(toks | t)
            if ov > best_ov:
                best, best_ov = s, ov
        return best

    def _paraphrase_pass(self, sents) -> Dict[int, SentenceMatch]:
        corpus = self._corpus_sentences()
        if not corpus:
            return {}
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        try:
            vec.fit([c[1] for c in corpus] + [s[0] for s in sents])
        except ValueError:
            return {}
        B = vec.transform([c[1] for c in corpus])
        out: Dict[int, SentenceMatch] = {}
        step = 400
        for start in range(0, len(sents), step):
            chunk = sents[start:start + step]
            A = vec.transform([c[0] for c in chunk])
            sims = (A @ B.T).toarray()
            idx, val = sims.argmax(axis=1), sims.max(axis=1)
            for j, (ci, v) in enumerate(zip(idx, val)):
                if v >= self.para_threshold:
                    s, a, b = chunk[j]
                    out[start + j] = SentenceMatch(s, a, b, corpus[ci][0], round(float(v), 3),
                                                   "paraphrase", corpus[ci][1])
        return out

    def _semantic_pass(self, sents) -> Dict[int, SentenceMatch]:
        corpus = self._corpus_sentences()
        if not corpus:
            return {}
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer
            self._st_model = SentenceTransformer(self.semantic_model_name)
        E_c = self._st_model.encode([c[1] for c in corpus], normalize_embeddings=True, show_progress_bar=False)
        E_s = self._st_model.encode([s[0] for s in sents], normalize_embeddings=True, show_progress_bar=False)
        sims = E_s @ E_c.T
        out = {}
        for j, (ci, v) in enumerate(zip(sims.argmax(axis=1), sims.max(axis=1))):
            if v >= self.semantic_threshold:
                s, a, b = sents[j]
                out[j] = SentenceMatch(s, a, b, corpus[ci][0], round(float(v), 3), "semantic", corpus[ci][1])
        return out


# ---------------------------------------------------------------------------
# 2. Indikator gaya AI
# ---------------------------------------------------------------------------

def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


class AIStyleAnalyzer:
    """
    Fitur gaya tulisan + skor heuristik + (opsional) classifier logistic regression
    yang bisa Anda latih dengan contoh teks manusia vs AI milik sendiri.
    """

    FEATURE_NAMES = ["cv_sentence_len", "mattr", "trigram_repeat", "transition_density",
                     "top_starter_share", "avg_word_len", "comma_per_sentence", "mean_sentence_len"]

    def __init__(self):
        self.clf = None
        self.scaler = None

    # ---- fitur ----
    def features(self, text: str) -> Dict[str, float]:
        sents = [s for s, _, _ in split_sentences(text)]
        toks = tokenize(text)
        n = max(1, len(toks))
        lens = np.array([len(tokenize(s)) for s in sents]) if sents else np.array([0])
        mean_len = float(lens.mean()) if lens.size else 0.0
        cv = float(lens.std() / mean_len) if mean_len > 0 else 0.0

        # MATTR (window 50)
        w = 50
        if len(toks) >= w:
            vals = [len(set(toks[i:i + w])) / w for i in range(0, len(toks) - w + 1, 10)]
            mattr = float(np.mean(vals))
        else:
            mattr = len(set(toks)) / n

        # Repetition is measured only inside prose-like sentences. The previous
        # document-wide token stream counted trigrams crossing sentence boundaries
        # and was highly sensitive to PDF tables, numeric output, and short fragments.
        tri_c = Counter()
        eligible_trigrams = 0
        for sentence, _, _ in split_sentences(text):
            sentence_tokens = tokenize(sentence)
            alpha_tokens = [t for t in sentence_tokens if not t.isdigit()]
            numeric_ratio = 1.0 - (len(alpha_tokens) / max(1, len(sentence_tokens)))
            # Ignore table-like / numeric-heavy fragments and very short lines.
            if len(alpha_tokens) < 5 or numeric_ratio > 0.30:
                continue
            for i in range(len(sentence_tokens) - 2):
                tri = sentence_tokens[i:i + 3]
                # Function-word phrases are common in formal academic prose;
                # only count trigrams made entirely of content words.
                if all(token not in STOPWORDS and not token.isdigit() for token in tri):
                    tri_c[" ".join(tri)] += 1
                    eligible_trigrams += 1
        # Ignore the first two occurrences of a phrase: a technical term or
        # ordinary repeated phrase appearing twice is not treated as a strong signal.
        repeated = sum(max(0, count - 2) for count in tri_c.values())
        rep = repeated / max(1, eligible_trigrams)

        # Count complete token sequences, not substrings inside unrelated words.
        # This prevents false hits such as "displays a crucial role" matching
        # the transition phrase "plays a crucial role".
        trans_hits = 0
        # Count transition phrases within each sentence only. A phrase must not
        # be assembled accidentally from the end of one sentence and the start
        # of the next sentence.
        sentence_token_lists = [tokenize(sentence) for sentence, _, _ in split_sentences(text)]
        for sentence_tokens in sentence_token_lists:
            for transition in TRANSITIONS:
                phrase_tokens = tokenize(transition)
                width = len(phrase_tokens)
                if not width:
                    continue
                trans_hits += sum(
                    sentence_tokens[i:i + width] == phrase_tokens
                    for i in range(len(sentence_tokens) - width + 1)
                )
        trans_density = trans_hits / n

        starters = Counter(tokenize(s)[0] for s in sents if tokenize(s))
        top_share = (starters.most_common(1)[0][1] / max(1, len(sents))) if starters else 0.0

        return {
            "cv_sentence_len": cv,
            "mattr": mattr,
            "trigram_repeat": rep,
            "transition_density": trans_density,
            "top_starter_share": top_share,
            "avg_word_len": float(np.mean([len(t) for t in toks])) if toks else 0.0,
            "comma_per_sentence": text.count(",") / max(1, len(sents)),
            "mean_sentence_len": mean_len,
        }

    @staticmethod
    def score_components(f: Dict[str, float]) -> Dict[str, float]:
        """
        Kontribusi transparan dari lima sinyal heuristik (dalam poin dari 100).
        Ini bukan probabilitas AI dan tidak dikalibrasi terhadap populasi dokumen.
        """
        b = _clip((0.55 - f["cv_sentence_len"]) / 0.35)
        # Use a smooth response instead of the old hard threshold. The old
        # clip(rep / 0.08) assigned the maximum 20 points to every document
        # whose trigram repetition exceeded 8%, making unrelated documents
        # collapse to the same exact score. This curve remains monotonic and
        # differentiates stronger repetition without reaching a flat 20-point cap.
        trigram_repeat = max(0.0, min(1.0, f["trigram_repeat"]))
        r = 1.0 - math.exp(-trigram_repeat / 0.20)
        t = _clip((f["transition_density"] - 0.01) / 0.03)
        s = _clip((f["top_starter_share"] - 0.15) / 0.25)
        v = _clip((0.60 - f["mattr"]) / 0.20)
        return {
            "Sentence-length uniformity": round(35.0 * b, 3),
            "Repeated trigrams": round(20.0 * r, 3),
            "Transition density": round(20.0 * t, 3),
            "Repeated sentence starters": round(15.0 * s, 3),
            "Low lexical diversity": round(10.0 * v, 3),
        }

    @staticmethod
    def heuristic_score(f: Dict[str, float]) -> float:
        # Keep full precision internally; UI decides how much precision to display.
        return sum(AIStyleAnalyzer.score_components(f).values()) / 100.0

    @staticmethod
    def label(score: float) -> str:
        return "rendah" if score < 0.35 else ("sedang" if score < 0.60 else "tinggi")

    # ---- analisis ----
    def analyze(self, text: str, min_par_words: int = 40,
                with_perplexity: bool = False, ppl_model: str = "gpt2") -> AIStyleResult:
        body = strip_references(normalize(text))[0]
        f = self.features(body)
        score = self.heuristic_score(f)
        res = AIStyleResult(
            score=round(score, 6),
            label=self.label(score),
            features={k: round(v, 6) for k, v in f.items()},
            components=self.score_components(f),
        )

        for i, p in enumerate(re.split(r"\n\s*\n", body)):
            if len(tokenize(p)) < min_par_words:
                continue
            pf = self.features(p)
            ps = self.heuristic_score(pf)
            res.paragraphs.append({"index": i, "score": round(ps, 3), "label": self.label(ps),
                                   "words": len(tokenize(p)), "preview": p.strip()[:140]})

        if self.clf is not None:
            res.classifier_prob = round(self.predict_proba(body), 4)
        if with_perplexity:
            try:
                res.perplexity = round(perplexity(body, ppl_model), 2)
            except Exception as e:  # model/lib tidak tersedia
                res.note += f" (Perplexity tidak tersedia: {e})"
        return res

    # ---- classifier yang bisa dilatih ----
    def _vec(self, text: str) -> np.ndarray:
        f = self.features(text)
        return np.array([f[k] for k in self.FEATURE_NAMES], dtype=float)

    def fit(self, texts: Sequence[str], labels: Sequence[int], chunk_words: int = 120):
        """labels: 1 = AI, 0 = manusia. Teks dipecah ke potongan ~chunk_words agar data lebih banyak."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        X, y = [], []
        for t, lab in zip(texts, labels):
            words = t.split()
            for i in range(0, max(1, len(words) - chunk_words // 2), chunk_words):
                chunk = " ".join(words[i:i + chunk_words])
                if len(words[i:i + chunk_words]) >= 40:
                    X.append(self._vec(chunk)); y.append(lab)
        if len(set(y)) < 2:
            raise ValueError("Butuh minimal contoh dari kedua kelas (manusia & AI).")
        self.scaler = StandardScaler().fit(np.array(X))
        self.clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(
            self.scaler.transform(np.array(X)), y)
        return self

    def predict_proba(self, text: str) -> float:
        if self.clf is None:
            raise RuntimeError("Classifier belum dilatih. Panggil fit() atau load().")
        x = self.scaler.transform(self._vec(text).reshape(1, -1))
        return float(self.clf.predict_proba(x)[0, 1])

    def save(self, path: str):
        import joblib
        joblib.dump({"clf": self.clf, "scaler": self.scaler}, path)

    def load(self, path: str):
        import joblib
        d = joblib.load(path)
        self.clf, self.scaler = d["clf"], d["scaler"]
        return self


_PPL_CACHE: Dict[str, Tuple] = {}


def perplexity(text: str, model_name: str = "gpt2", max_tokens: int = 512) -> float:
    """Perplexity rata-rata dengan model bahasa HuggingFace (rendah = lebih 'mudah ditebak')."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if model_name not in _PPL_CACHE:
        _PPL_CACHE[model_name] = (AutoTokenizer.from_pretrained(model_name),
                                  AutoModelForCausalLM.from_pretrained(model_name).eval())
    tok, model = _PPL_CACHE[model_name]
    ids = tok(text, return_tensors="pt", truncation=True, max_length=max_tokens).input_ids
    with torch.no_grad():
        loss = model(ids, labels=ids).loss
    return float(math.exp(loss.item()))


# ---------------------------------------------------------------------------
# 3. Pemeriksa sitasi
# ---------------------------------------------------------------------------

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+", re.IGNORECASE)
YEAR_RE = re.compile(r"\b((?:19|20)\d{2}[a-z]?)\b")
SURNAME = r"[A-Z][A-Za-z\u00C0-\u024F'’\-]+"
APA_PAREN = re.compile(
    rf"\(([^()]*?(?:{SURNAME})[^()]*?(?:19|20)\d{{2}}[a-z]?[^()]*?)\)")
APA_NARR = re.compile(
    rf"({SURNAME})(?:\s+(?:et al\.?|dan|and|&)\s*(?:{SURNAME})?)?\s*\(((?:19|20)\d{{2}}[a-z]?)\)")
NUMERIC = re.compile(r"\[(\d+(?:\s*[,–\-]\s*\d+)*)\]")


class CitationChecker:
    def check(self, text: str, validate_doi: bool = False) -> CitationResult:
        text = normalize(text)
        body, refs_text = strip_references(text)
        res = CitationResult()
        refs = self._split_references(refs_text)
        res.n_references = len(refs)

        numeric = NUMERIC.findall(body)
        apa_pairs = self._author_year_pairs(body)
        if len(numeric) >= max(3, len(apa_pairs)):
            res.style = "numerik (IEEE/Vancouver)"
            self._check_numeric(body, refs, res)
        else:
            res.style = "penulis-tahun (APA/Harvard)"
            self._check_author_year(apa_pairs, refs, res)

        res.dois = sorted({d.rstrip(".,;)") for d in DOI_RE.findall(refs_text)})
        if not refs:
            res.issues.append("Daftar pustaka tidak ditemukan (heading 'Daftar Pustaka'/'References').")
        if validate_doi:
            for d in res.dois:
                res.doi_status[d] = validate_doi_crossref(d)
        return res

    @staticmethod
    def _split_references(refs_text: str) -> List[str]:
        refs_text = refs_text.strip()
        if not refs_text:
            return []
        blocks = [b.strip() for b in re.split(r"\n\s*\n", refs_text) if b.strip()]
        if len(blocks) <= 1:  # satu entri per baris, sambung baris lanjutan
            lines, entries = refs_text.split("\n"), []
            for ln in lines:
                ln = ln.strip()
                if not ln:
                    continue
                starts_new = bool(re.match(r"^(\[\d+\]|\d+[.)]\s|" + SURNAME + r",)", ln))
                if starts_new or not entries:
                    entries.append(ln)
                else:
                    entries[-1] += " " + ln
            return entries
        return [re.sub(r"\s*\n\s*", " ", b) for b in blocks]

    @staticmethod
    def _author_year_pairs(body: str) -> List[Tuple[str, str]]:
        pairs = []
        for m in APA_PAREN.finditer(body):
            for part in re.split(r";", m.group(1)):
                a = re.search(SURNAME, part)
                y = YEAR_RE.search(part)
                if a and y:
                    pairs.append((a.group(0), y.group(1)))
        for m in APA_NARR.finditer(body):
            pairs.append((m.group(1), m.group(2)))
        return pairs

    def _check_author_year(self, pairs, refs, res: CitationResult):
        res.n_in_text = len(pairs)
        ref_keys = []
        for r in refs:
            first = re.match(r"\s*(" + SURNAME + ")", r)
            y = YEAR_RE.search(r)
            if not y:
                res.refs_without_year.append(r[:100])
            ref_keys.append((first.group(1).lower() if first else "", y.group(1)[:4] if y else ""))
        cited = set()
        for a, y in set(pairs):
            hit = [i for i, (ra, ry) in enumerate(ref_keys) if ra == a.lower() and ry == y[:4]]
            if hit:
                cited.update(hit)
            else:
                res.uncited_in_text.append(f"{a} ({y})")
        res.unused_references = [refs[i][:120] for i in range(len(refs)) if i not in cited]
        res.uncited_in_text.sort()
        if res.uncited_in_text:
            res.issues.append(f"{len(res.uncited_in_text)} sitasi di teks tidak ditemukan di daftar pustaka.")
        if res.unused_references:
            res.issues.append(f"{len(res.unused_references)} referensi tidak dikutip di teks.")
        if res.refs_without_year:
            res.issues.append(f"{len(res.refs_without_year)} referensi tanpa tahun.")

    def _check_numeric(self, body: str, refs, res: CitationResult):
        nums = set()
        for grp in NUMERIC.findall(body):
            for part in re.split(r"\s*,\s*", grp):
                if re.search(r"[–\-]", part):
                    a, b = re.split(r"\s*[–\-]\s*", part)[:2]
                    if a.isdigit() and b.isdigit() and int(b) >= int(a) and int(b) - int(a) < 200:
                        nums.update(range(int(a), int(b) + 1))
                elif part.strip().isdigit():
                    nums.add(int(part))
        res.n_in_text = len(nums)
        n_ref = len(refs)
        res.uncited_in_text = [f"[{n}]" for n in sorted(nums) if n > n_ref or n < 1]
        res.unused_references = [refs[i - 1][:120] for i in range(1, n_ref + 1) if i not in nums]
        if res.uncited_in_text:
            res.issues.append("Ada nomor sitasi yang melebihi jumlah referensi.")
        if res.unused_references:
            res.issues.append(f"{len(res.unused_references)} referensi tidak dikutip di teks.")


# ---------------------------------------------------------------------------
# Sumber terbuka (opsional, butuh internet + requests)
# ---------------------------------------------------------------------------

def validate_doi_crossref(doi: str, timeout: int = 10) -> str:
    try:
        import requests
        r = requests.get(f"https://api.crossref.org/works/{doi}", timeout=timeout)
        if r.status_code == 200:
            t = (r.json().get("message", {}).get("title") or [""])[0]
            return f"valid: {t[:100]}"
        return "tidak ditemukan"
    except Exception as e:
        return f"gagal cek ({type(e).__name__})"


class OpenSourceSearcher:
    """Ambil judul+abstrak dari OpenAlex/Crossref untuk dijadikan korpus tambahan."""

    @staticmethod
    def openalex(query: str, max_results: int = 10, timeout: int = 15) -> Dict[str, str]:
        import requests
        r = requests.get("https://api.openalex.org/works",
                         params={"search": query[:300], "per-page": max_results}, timeout=timeout)
        r.raise_for_status()
        out = {}
        for w in r.json().get("results", []):
            inv = w.get("abstract_inverted_index") or {}
            words = sorted(((pos, wd) for wd, ps in inv.items() for pos in ps))
            abstract = " ".join(wd for _, wd in words)
            title = w.get("title") or ""
            if abstract or title:
                out[f"OpenAlex: {title[:80]}"] = f"{title}. {abstract}"
        return out

    @staticmethod
    def crossref(query: str, max_results: int = 10, timeout: int = 15) -> Dict[str, str]:
        import requests
        r = requests.get("https://api.crossref.org/works",
                         params={"query": query[:300], "rows": max_results}, timeout=timeout)
        r.raise_for_status()
        out = {}
        for it in r.json().get("message", {}).get("items", []):
            title = (it.get("title") or [""])[0]
            abstract = re.sub(r"<[^>]+>", " ", it.get("abstract", "") or "")
            if title or abstract:
                out[f"Crossref: {title[:80]}"] = f"{title}. {abstract}"
        return out

    @classmethod
    def keyword_query(cls, text: str, n: int = 12) -> str:
        toks = tokenize(text, keep_stop=False)
        return " ".join(w for w, _ in Counter(t for t in toks if len(t) > 4).most_common(n))


# ---------------------------------------------------------------------------
# Fasad: satu pintu untuk Streamlit
# ---------------------------------------------------------------------------

class DocumentChecker:
    def __init__(self, **similarity_kwargs):
        self.similarity = SimilarityEngine(**similarity_kwargs)
        self.ai = AIStyleAnalyzer()
        self.citations = CitationChecker()

    def add_corpus_document(self, doc_id: str, text: str):
        self.similarity.add_document(doc_id, text)

    def add_corpus_file(self, data: bytes, filename: str):
        self.add_corpus_document(filename, extract_text(data, filename))

    def add_open_sources(self, text: str, use_openalex: bool = True, use_crossref: bool = True,
                         max_results: int = 10) -> int:
        q = OpenSourceSearcher.keyword_query(text)
        found: Dict[str, str] = {}
        if use_openalex:
            try: found.update(OpenSourceSearcher.openalex(q, max_results))
            except Exception: pass
        if use_crossref:
            try: found.update(OpenSourceSearcher.crossref(q, max_results))
            except Exception: pass
        for k, v in found.items():
            self.similarity.add_document(k, v, exclude_references=False)
        return len(found)

    def load_ai_classifier(self, path: str):
        self.ai.load(path)

    def run(self, text: str, *, check_similarity: bool = True, check_ai: bool = True,
            check_citations: bool = True, validate_doi: bool = False,
            with_perplexity: bool = False, exclude_references: bool = True,
            exclude_quotes: bool = True) -> CheckReport:
        text = normalize(text)
        sim = self.similarity.check(text, exclude_references, exclude_quotes) if check_similarity else SimilarityResult()
        ai = self.ai.analyze(text, with_perplexity=with_perplexity) if check_ai else AIStyleResult()
        cit = self.citations.check(text, validate_doi) if check_citations else CitationResult()
        return CheckReport(sim, ai, cit, text)

    def run_file(self, data: bytes, filename: str, **kwargs) -> CheckReport:
        return self.run(extract_text(data, filename), **kwargs)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_src = ("Pengelolaan jalan hauling yang baik sangat menentukan produktivitas alat angkut pada tambang terbuka. "
                "Kemiringan jalan, lebar jalan, dan kondisi permukaan harus dirancang sesuai kapasitas dump truck.")
    demo_doc = ("Pendahuluan\n\nPengelolaan jalan hauling yang baik sangat menentukan produktivitas alat angkut pada tambang terbuka. "
                "Penelitian ini membahas hal lain yang sepenuhnya berbeda dari sumber (Santoso, 2020).\n\n"
                "Daftar Pustaka\n\nSantoso, B. (2020). Manajemen tambang. Jakarta: Pustaka.\n")
    chk = DocumentChecker()
    chk.add_corpus_document("sumber_demo", demo_src)
    print(chk.run(demo_doc).summary())