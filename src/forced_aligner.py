"""Multilingual MMS_FA forced alignment + PVQD sentence/vowel separation + VCV target extraction."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Any

import numpy as np
import parselmouth
from parselmouth.praat import call
import torch
import torchaudio
from torchaudio.pipelines._wav2vec2 import utils as w2v_utils


@dataclass(frozen=True)
class TargetVCV:
    token_id: str
    word: str
    consonant: str
    manner: str         # 'fricative', 'stop', 'glottal_h'
    boundary: str       # 'word_medial', 'word_boundary'
    word_idx: int       # index into word transcript
    char_in_word: int   # character index inside target word (or 0 for word-initial across vowel boundary)


# English CAPE-V 6 sentences word list (36 words)
PVQD_WORDS = [
    "the", "blue", "spot", "is", "on", "the", "key", "again",
    "how", "hard", "did", "he", "hit", "him",
    "we", "were", "away", "a", "year", "ago",
    "we", "eat", "eggs", "every", "easter",
    "my", "mama", "makes", "lemon", "muffins",
    "peter", "will", "keep", "at", "the", "peak",
]

CAPE_V_SENTS: dict[str, list[str]] = {
    "s1": ["the", "blue", "spot", "is", "on", "the", "key", "again"],
    "s2": ["how", "hard", "did", "he", "hit", "him"],
    "s3": ["we", "were", "away", "a", "year", "ago"],
    "s4": ["we", "eat", "eggs", "every", "easter"],
    "s5_muf": ["my", "mama", "makes", "lemon", "muffins"],
    "s5_jam": ["my", "mama", "makes", "lemon", "jam"],
    "s6": ["peter", "will", "keep", "at", "the", "peak"],
}

PVQD_SENT_TARGETS: dict[str, list[TargetVCV]] = {
    "s1": [TargetVCV("en_the_key_k", "key", "k", "stop", "word_boundary", 6, 0)],
    "s2": [
        TargetVCV("en_how_hard_h", "hard", "h", "glottal_h", "word_boundary", 1, 0),
        TargetVCV("en_he_hit_h", "hit", "h", "glottal_h", "word_boundary", 4, 0),
    ],
    "s4": [TargetVCV("en_eat_eggs_t", "eat", "t", "stop", "word_boundary", 1, 2)],
    "s5_muf": [TargetVCV("en_muffins_f", "muffins", "f", "fricative", "word_medial", 4, 2)],
    "s6": [
        TargetVCV("en_peter_t", "peter", "t", "stop", "word_medial", 0, 2),
        TargetVCV("en_keep_at_p", "keep", "p", "stop", "word_boundary", 2, 3),
    ],
}

_CAPE_V_ANCHORS: list[tuple[str, str]] = [
    ("s1", r"BLUE|SPOT|KEY|AGAIN"),
    ("s2", r"HOW|HARD|HIT|HIM"),
    ("s3", r"AWAY|YEAR|AGO"),
    ("s4", r"EAT|EGGS|EASTER"),
    ("s5", r"MAMA|MAMMA|MAKES|LEMON|LIMON|MUFFIN|JAM"),
    ("s6", r"PETER|KEEP|PEAK"),
]

PVQD_TARGETS = [
    TargetVCV("en_the_key_k", "key", "k", "stop", "word_boundary", 6, 0),
    TargetVCV("en_how_hard_h", "hard", "h", "glottal_h", "word_boundary", 9, 0),
    TargetVCV("en_he_hit_h", "hit", "h", "glottal_h", "word_boundary", 12, 0),
    TargetVCV("en_eat_eggs_t", "eat", "t", "stop", "word_boundary", 21, 2),
    TargetVCV("en_muffins_f", "muffins", "f", "fricative", "word_medial", 29, 2),
    TargetVCV("en_peter_t", "peter", "t", "stop", "word_medial", 30, 2),
    TargetVCV("en_keep_at_p", "keep", "p", "stop", "word_boundary", 32, 3),
]

# German SVD sentence: "Guten Morgen, wie geht es Ihnen?"
SVD_WORDS = ["guten", "morgen", "wie", "geht", "es", "ihnen"]
SVD_TARGETS = [
    TargetVCV("de_guten_t", "guten", "t", "stop", "word_medial_nasal", 0, 2),
    TargetVCV("de_geht_es_t", "geht", "t", "stop", "word_boundary_glottal", 3, 3),
    TargetVCV("de_es_ihnen_s", "es", "s", "fricative", "word_boundary_glottal", 4, 1),
]

# Portuguese AVFAD CAPE-V sentences (004..009) and O Sol passage (010)
AVFAD_SENTENCES = {
    "004": (
        ["a", "marta", "e", "o", "avo", "vivem", "naquele", "casarao", "rosa", "velho"],
        [
            TargetVCV("pt_cap_naquele_k", "naquele", "k", "stop", "word_medial", 6, 2),
            TargetVCV("pt_cap_casarao_k", "casarao", "k", "stop", "word_boundary", 7, 0),
        ],
    ),
    "005": (
        ["sofia", "saiu", "sedo", "da", "sala"],
        [
            TargetVCV("pt_cap_sofia_f", "sofia", "f", "fricative", "word_medial", 0, 2),
            TargetVCV("pt_cap_saiu_s", "saiu", "s", "fricative", "word_boundary", 1, 0),
            TargetVCV("pt_cap_cedo_s", "cedo", "s", "fricative", "word_boundary", 2, 0),
            TargetVCV("pt_cap_sala_s", "sala", "s", "fricative", "word_boundary", 4, 0),
        ],
    ),
    "007": (
        ["agora", "e", "hora", "de", "acabar"],
        [
            TargetVCV("pt_cap_acabar_k", "acabar", "k", "stop", "word_medial", 4, 1),
        ],
    ),
    "009": (
        ["u", "tiago", "comeu", "quatro", "peras"],
        [
            TargetVCV("pt_cap_tiago_t", "tiago", "t", "stop", "word_boundary", 1, 0),
            TargetVCV("pt_cap_comeu_k", "comeu", "k", "stop", "word_boundary", 2, 0),
            TargetVCV("pt_cap_peras_p", "peras", "p", "stop", "word_boundary", 4, 0),
        ],
    ),
}

AVFAD_OSOL_WORDS = [
    "o", "vento", "norte", "e", "o", "sol", "discutiam", "qual", "dos", "dois", "era", "o", "mais", "forte",
    "quando", "sucedeu", "passar", "um", "viajante", "envolto", "numa", "capa",
    "ao", "velo", "poem", "se", "de", "acordo", "em", "como", "aquele", "que", "primeiro",
    "conseguisse", "obrigar", "o", "viajante", "a", "tirar", "a", "capa", "seria", "considerado", "o", "mais", "forte",
    "o", "vento", "norte", "comecou", "a", "soprar", "com", "muita", "furia",
    "mas", "quanto", "mais", "soprava", "mais", "o", "viajante", "se", "aconchegava", "a", "sua", "capa",
    "ate", "que", "o", "vento", "norte", "desistiu",
    "o", "sol", "brilhou", "entao", "com", "todo", "o", "esplendor", "e", "imediatamente", "o", "viajante", "tirou", "a", "capa",
    "o", "vento", "norte", "teve", "assim", "de", "reconhecer", "a", "superioridade", "do", "sol",
]

AVFAD_OSOL_TARGETS = [
    TargetVCV("pt_sol_passar_s", "passar", "s", "fricative", "word_medial", 16, 2),
    TargetVCV("pt_sol_capa1_p", "capa", "p", "stop", "word_medial", 21, 2),
    TargetVCV("pt_sol_acordo_k", "acordo", "k", "stop", "word_medial", 27, 1),
    TargetVCV("pt_sol_aquele_k", "aquele", "k", "stop", "word_medial", 30, 1),
    TargetVCV("pt_sol_conseguisse_s", "conseguisse", "s", "fricative", "word_medial", 33, 8),
    TargetVCV("pt_sol_capa2_p", "capa", "p", "stop", "word_medial", 40, 2),
    TargetVCV("pt_sol_comecou_s", "comecou", "s", "fricative", "word_medial", 49, 4),
    TargetVCV("pt_sol_soprar_s", "soprar", "s", "fricative", "word_boundary", 51, 0),
    TargetVCV("pt_sol_furia_f", "furia", "f", "fricative", "word_medial", 54, 0),
    TargetVCV("pt_sol_soprava_s", "soprava", "s", "fricative", "word_medial", 58, 0),
    TargetVCV("pt_sol_aconchegava_k", "aconchegava", "k", "stop", "word_medial", 63, 1),
    TargetVCV("pt_sol_sua_s", "sua", "s", "fricative", "word_boundary", 65, 0),
    TargetVCV("pt_sol_capa3_p", "capa", "p", "stop", "word_medial", 66, 2),
    TargetVCV("pt_sol_ate_t", "ate", "t", "stop", "word_medial", 67, 1),
    TargetVCV("pt_sol_tirou_t", "tirou", "t", "stop", "word_boundary", 85, 0),
    TargetVCV("pt_sol_capa4_p", "capa", "p", "stop", "word_medial", 87, 2),
    TargetVCV("pt_sol_assim_s", "assim", "s", "fricative", "word_medial", 92, 1),
    TargetVCV("pt_sol_superioridade_s", "superioridade", "s", "fricative", "word_boundary", 96, 0),
    TargetVCV("pt_sol_super_p", "superioridade", "p", "stop", "word_medial", 96, 2),
]


class MMSForcedAligner:
    """Singleton wrapper around torchaudio.pipelines.MMS_FA for English, Portuguese, and German."""

    def __init__(self, quantize: bool = True) -> None:
        self.bundle = torchaudio.pipelines.MMS_FA
        ckpt = os.path.join(torch.hub.get_dir(), "checkpoints", "model.pt")
        if os.path.exists(ckpt):
            sd = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)
            rm = set(self.bundle._remove_aux_axis)
            for k in ("aux.weight", "aux.bias"):
                if k in sd:
                    t = sd[k]
                    keep = [i for i in range(t.shape[0]) if i not in rm]
                    sd[k] = t[keep].clone()
            with torch.device("meta"):
                model = w2v_utils._get_model(self.bundle._model_type, self.bundle._params)
            model.load_state_dict(sd, assign=True)
            model = w2v_utils._extend_model(
                model,
                normalize_waveform=self.bundle._normalize_waveform,
                apply_log_softmax=True,
                append_star=True,
            )
            model.eval()
            del sd
        else:
            model = self.bundle.get_model().eval()
        if quantize:
            model = torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8
            )
        self.model = model
        self.tokenizer = self.bundle.get_tokenizer()
        self.aligner = self.bundle.get_aligner()
        self.sr = int(self.bundle.sample_rate)

    def _decode_mms_spans(
        self, emission_i: torch.Tensor, wav_len: int, words: list[str], t_offset: float
    ) -> tuple[list[dict[str, Any]], float]:
        tokens = self.tokenizer(words)
        spans = self.aligner(emission_i, tokens)
        ratio = wav_len / emission_i.size(0) / self.sr
        out = []
        scores = []
        for w, sp in zip(words, spans):
            c_spans = [
                {
                    "char": ch,
                    "start": t_offset + s.start * ratio,
                    "end": t_offset + s.end * ratio,
                    "score": float(s.score),
                }
                for ch, s in zip(w, sp)
            ]
            w_score = float(np.mean([c["score"] for c in c_spans])) if c_spans else 0.0
            scores.append(w_score)
            out.append(
                {
                    "word": w,
                    "start": t_offset + sp[0].start * ratio,
                    "end": t_offset + sp[-1].end * ratio,
                    "score": w_score,
                    "chars": c_spans,
                }
            )
        return out, float(np.mean(scores)) if scores else 0.0

    def align_words(
        self, y: np.ndarray, sr: int, words: list[str], t_offset: float = 0.0
    ) -> tuple[list[dict[str, Any]], float]:
        """Run MMS_FA on signal y[t_offset:] and return word + char timing spans in original seconds."""
        wav = torch.tensor(np.asarray(y, dtype=np.float32), dtype=torch.float32)
        if wav.ndim > 1:
            wav = wav[:, 0]
        wav = wav.unsqueeze(0)
        if sr != self.sr:
            wav = torchaudio.functional.resample(wav, sr, self.sr)
        with torch.inference_mode():
            emission, _ = self.model(wav)
        return self._decode_mms_spans(emission[0], wav.size(1), words, t_offset)

    def align_words_batch(
        self, items: list[tuple[np.ndarray, int, list[str], float]]
    ) -> list[tuple[list[dict[str, Any]], float]]:
        """Batched MMS_FA inference matching single-utterance emissions cleanly."""
        if not items:
            return []
        if len(items) == 1:
            return [self.align_words(*items[0])]
        wavs = []
        raw_lens = []
        for y, sr, _, _ in items:
            w = torch.tensor(np.asarray(y, dtype=np.float32), dtype=torch.float32)
            if w.ndim > 1:
                w = w[:, 0]
            if sr != self.sr:
                w = torchaudio.functional.resample(w.unsqueeze(0), sr, self.sr).squeeze(0)
            if self.model.normalize_waveform:
                w = torch.nn.functional.layer_norm(w, w.shape)
            raw_lens.append(int(w.numel()))
            wavs.append(w)
        lens = torch.tensor(raw_lens, dtype=torch.int32)
        batch = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True)
        with torch.inference_mode():
            emb_raw, lens_out = self.model.model(batch, lens)
            emb = torch.nn.functional.log_softmax(emb_raw, dim=-1)
            star = torch.zeros((emb.size(0), emb.size(1), 1), dtype=emb.dtype, device=emb.device)
            emb = torch.cat((emb, star), dim=-1)
        results = []
        for i, (_, _, words, t_offset) in enumerate(items):
            li = int(lens_out[i]) if lens_out is not None else emb.size(1)
            results.append(self._decode_mms_spans(emb[i, :li], raw_lens[i], words, t_offset))
        return results


class BaseEnglishForcedAligner:
    """Fast 95M-param WAV2VEC2_ASR_BASE_960H English CTC forced aligner with batched inference."""

    def __init__(self) -> None:
        self.bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.model = self.bundle.get_model().eval()
        self.labels = self.bundle.get_labels()
        self.dic = {c: i for i, c in enumerate(self.labels)}
        self.sep_id = self.dic["|"]
        self.sr = int(self.bundle.sample_rate)

    def _decode_base_spans(
        self, em_lp: torch.Tensor, wav_len: int, words: list[str], t_offset: float
    ) -> tuple[list[dict[str, Any]], float]:
        tr = "|".join(words).upper()
        tok = torch.tensor([[self.dic[c] for c in tr]], dtype=torch.int32)
        path, sc = torchaudio.functional.forced_align(em_lp.unsqueeze(0), tok, blank=0)
        spans = torchaudio.functional.merge_tokens(path[0], sc[0].exp())
        ratio = wav_len / em_lp.size(0) / self.sr
        words_chars: list[list[dict[str, Any]]] = []
        cur: list[dict[str, Any]] = []
        for s in spans:
            if s.token == self.sep_id:
                words_chars.append(cur)
                cur = []
            else:
                cur.append(
                    {
                        "char": self.labels[s.token].lower(),
                        "start": t_offset + s.start * ratio,
                        "end": t_offset + s.end * ratio,
                        "score": float(s.score),
                    }
                )
        words_chars.append(cur)
        out = []
        scores = []
        for w, ch_list in zip(words, words_chars):
            if not ch_list:
                continue
            w_score = float(np.mean([c["score"] for c in ch_list]))
            scores.append(w_score)
            out.append(
                {
                    "word": w,
                    "start": ch_list[0]["start"],
                    "end": ch_list[-1]["end"],
                    "score": w_score,
                    "chars": ch_list,
                }
            )
        return out, float(np.mean(scores)) if scores else 0.0

    def _forward_emissions_batch(
        self, items: list[tuple[np.ndarray, int]]
    ) -> list[tuple[torch.Tensor, int]]:
        wavs = []
        raw_lens = []
        for y, sr in items:
            w = torch.tensor(np.asarray(y, dtype=np.float32), dtype=torch.float32)
            if w.ndim > 1:
                w = w[:, 0]
            if sr != self.sr:
                w = torchaudio.functional.resample(w.unsqueeze(0), sr, self.sr).squeeze(0)
            raw_lens.append(int(w.numel()))
            wavs.append(w)
        if len(wavs) == 1:
            with torch.inference_mode():
                em, _ = self.model(wavs[0].unsqueeze(0))
            em_lp = torch.log_softmax(em, dim=-1)
            return [(em_lp[0], raw_lens[0])]
        lens = torch.tensor(raw_lens, dtype=torch.int32)
        batch = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True)
        with torch.inference_mode():
            emb, lens_out = self.model(batch, lens)
            em_lp = torch.log_softmax(emb, dim=-1)
        out = []
        for i in range(len(wavs)):
            li = int(lens_out[i]) if lens_out is not None else em_lp.size(1)
            out.append((em_lp[i, :li], raw_lens[i]))
        return out

    def _greedy_decode(self, em_lp: torch.Tensor) -> str:
        ids = torch.argmax(em_lp, dim=-1).tolist()
        return "".join(self.labels[idx] for k, idx in enumerate(ids) if idx != 0 and (k == 0 or idx != ids[k - 1])).replace("|", " ").strip()

    def _detect_candidate_orders(self, greedy_txt: str) -> list[list[str]]:
        hits = []
        for s_key, pat in _CAPE_V_ANCHORS:
            m = re.search(pat, greedy_txt)
            if m:
                hits.append((m.start(), s_key))
        hits.sort()
        seen = set()
        orders: list[list[str]] = []
        candidates_raw = []
        if len(hits) >= 4:
            # Fill in any missed sentences at canonical relative spot or keep detected order
            det = [k for _, k in hits]
            if len(det) == 6:
                candidates_raw.append(det)
        candidates_raw.extend(
            [
                ["s1", "s2", "s3", "s4", "s5", "s6"],
                ["s3", "s1", "s2", "s4", "s5", "s6"],  # NYU ordering
                ["s1", "s2", "s3", "s4", "s6", "s5"],  # S5/S6 swapped (e.g., LA1001)
                ["s3", "s1", "s2", "s4", "s6", "s5"],
            ]
        )
        if 3 <= len(hits) <= 5:
            candidates_raw.append([k for _, k in hits])
        for ord_l in candidates_raw:
            t = tuple(ord_l)
            if t not in seen:
                seen.add(t)
                orders.append(ord_l)
        return orders

    def align_words(
        self, y: np.ndarray, sr: int, words: list[str], t_offset: float = 0.0
    ) -> tuple[list[dict[str, Any]], float]:
        return self.align_words_batch([(y, sr, words, t_offset)])[0]

    def align_words_batch(
        self, items: list[tuple[np.ndarray, int, list[str], float]]
    ) -> list[tuple[list[dict[str, Any]], float]]:
        if not items:
            return []
        ems = self._forward_emissions_batch([(y, sr) for y, sr, _, _ in items])
        return [
            self._decode_base_spans(em_i, rlen, words, t_offset)
            for (em_i, rlen), (_, _, words, t_offset) in zip(ems, items)
        ]

    def align_pvqd_adaptive_batch(
        self, items: list[tuple[np.ndarray, int, float]]
    ) -> list[dict[str, Any]]:
        """
        Single-forward-pass adaptive CAPE-V alignment for PVQD:
        Automatically resolves site sentence order (canonical vs NYU s3-first vs s5/s6 swap)
        and Sentence 5 lexical variant ('lemon muffins' vs 'lemon jam') from CTC posteriors.
        """
        if not items:
            return []
        ems = self._forward_emissions_batch([(y, sr) for y, sr, _ in items])
        out_list = []
        for (em_i, rlen), (_, _, t_offset) in zip(ems, items):
            greedy = self._greedy_decode(em_i)
            orders = self._detect_candidate_orders(greedy)
            s5_hint = "s5_jam" if (" JAM" in greedy and "MUFFIN" not in greedy) else "s5_muf"

            best_eff = -1.0
            best_order: list[str] = ["s1", "s2", "s3", "s4", "s5", "s6"]
            for ord_keys in orders:
                words_try = []
                for sk in ord_keys:
                    k_actual = s5_hint if sk == "s5" else sk
                    words_try.extend(CAPE_V_SENTS[k_actual])
                _, sc_try = self._decode_base_spans(em_i, rlen, words_try, t_offset)
                # Mild penalty for subset (<6 sentences) so missing-sentence subsets only win if full 6 truly fails
                eff = sc_try - (0.12 if len(ord_keys) < 6 else 0.0)
                if eff > best_eff:
                    best_eff = eff
                    best_order = ord_keys

            # Test s5_muf vs s5_jam specifically using word-level S5 target score on winning order
            chosen_s5 = s5_hint
            best_aligned: list[dict[str, Any]] = []
            best_sc = -1.0
            best_keys: list[str] = []
            if "s5" in best_order:
                cands_s5 = {}
                for s5_var in ("s5_muf", "s5_jam"):
                    keys_var = [s5_var if k == "s5" else k for k in best_order]
                    words_var = [w for k in keys_var for w in CAPE_V_SENTS[k]]
                    aln_v, sc_v = self._decode_base_spans(em_i, rlen, words_var, t_offset)
                    # Extract mean score specifically on the final S5 content word ("muffins" vs "jam")
                    s5_offset = sum(len(CAPE_V_SENTS[k]) for k in keys_var[: keys_var.index(s5_var)])
                    w5_score = aln_v[s5_offset + 4]["score"] if (s5_offset + 4) < len(aln_v) else 0.0
                    cands_s5[s5_var] = (w5_score, sc_v, aln_v, keys_var)
                m_sc = cands_s5["s5_muf"][0]
                j_sc = cands_s5["s5_jam"][0]
                chosen_s5 = "s5_jam" if (j_sc > m_sc + 0.08 or (" JAM" in greedy and m_sc < 0.25)) else "s5_muf"
                _, best_sc, best_aligned, best_keys = cands_s5[chosen_s5]
            else:
                best_keys = list(best_order)
                words_var = [w for k in best_keys for w in CAPE_V_SENTS[k]]
                best_aligned, best_sc = self._decode_base_spans(em_i, rlen, words_var, t_offset)
                chosen_s5 = "none"

            # Extract TargetVCVs anchored to exact local sentence word positions
            targets_out = []
            w_cursor = 0
            for sk in best_keys:
                s_len = len(CAPE_V_SENTS[sk])
                s_words = best_aligned[w_cursor : w_cursor + s_len]
                for t in PVQD_SENT_TARGETS.get(sk, []):
                    if t.word_idx < len(s_words):
                        w_info = s_words[t.word_idx]
                        chars = w_info["chars"]
                        if t.char_in_word < len(chars):
                            c_span = chars[t.char_in_word]
                            c_end = c_span["end"]
                            if t.char_in_word + 1 < len(chars) and chars[t.char_in_word + 1]["char"] == c_span["char"]:
                                c_end = chars[t.char_in_word + 1]["end"]
                            targets_out.append(
                                {
                                    "token_id": t.token_id,
                                    "word": t.word,
                                    "consonant": t.consonant,
                                    "manner": t.manner,
                                    "boundary": t.boundary,
                                    "c_start": c_span["start"],
                                    "c_end": c_end,
                                    "word_score": w_info["score"],
                                }
                            )
                w_cursor += s_len

            out_list.append(
                {
                    "words": best_aligned,
                    "align_score": best_sc,
                    "sent_order": ",".join(best_keys),
                    "s5_variant": chosen_s5,
                    "targets": targets_out,
                    "greedy_txt": greedy,
                }
            )
        return out_list


def find_pvqd_candidates(y: np.ndarray, sr: int) -> tuple[list[tuple[float, float]], list[tuple[float, float]], float]:
    """Identify speech segments and prioritized sentence-cluster window candidates for PVQD."""
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
    dur = float(snd.duration)
    tg = call(snd, "To TextGrid (silences)", 100.0, 0.0, -32.0, 0.25, 0.1, "silent", "sounding")
    n_int = int(call(tg, "Get number of intervals", 1))
    segs = []
    for i in range(1, n_int + 1):
        lab = str(call(tg, "Get label of interval", 1, i)).strip()
        if lab == "sounding":
            t0 = float(call(tg, "Get start time of interval", 1, i))
            t1 = float(call(tg, "Get end time of interval", 1, i))
            if t1 - t0 >= 0.20:
                segs.append((t0, t1))

    raw_cands: list[tuple[float, float]] = []
    if len(segs) >= 2:
        clusters: list[tuple[float, float, int]] = []
        cur_s: float | None = None
        cur_e: float | None = None
        cur_n = 0
        for s0, s1 in segs:
            if (s1 - s0) >= 4.2:
                if cur_s is not None and (cur_e - cur_s) >= 7.5 and cur_n >= 2:
                    clusters.append((cur_s, cur_e, cur_n))
                cur_s = None
                cur_e = None
                cur_n = 0
                continue
            if cur_s is None:
                cur_s, cur_e, cur_n = s0, s1, 1
            elif (s0 - cur_e) <= 4.5:
                cur_e = s1
                cur_n += 1
            else:
                if (cur_e - cur_s) >= 7.5 and cur_n >= 2:
                    clusters.append((cur_s, cur_e, cur_n))
                cur_s, cur_e, cur_n = s0, s1, 1
        if cur_s is not None and (cur_e - cur_s) >= 7.5 and cur_n >= 2:
            clusters.append((cur_s, cur_e, cur_n))
        clusters.sort(key=lambda c: (c[2], -abs((c[1] - c[0]) - 16.0)), reverse=True)
        for cs_a, cs_b, _ in clusters[:2]:
            raw_cands.append((max(0.0, cs_a - 0.15), min(dur, cs_b + 0.15)))

        idx_first_short = 0
        while idx_first_short < len(segs) - 2 and (segs[idx_first_short][1] - segs[idx_first_short][0]) >= 2.4:
            idx_first_short += 1
        idx_last_short = len(segs) - 1
        while idx_last_short > 1 and (segs[idx_last_short][1] - segs[idx_last_short][0]) >= 2.4:
            idx_last_short -= 1
        if idx_first_short > 0 and idx_last_short >= idx_first_short and idx_last_short < len(segs) - 1:
            raw_cands.append((max(0.0, segs[idx_first_short][0] - 0.15), min(dur, segs[idx_last_short][1] + 0.15)))
        if idx_first_short > 0:
            raw_cands.append((max(0.0, segs[idx_first_short][0] - 0.15), dur))
        if idx_last_short < len(segs) - 1:
            raw_cands.append((0.0, min(dur, segs[idx_last_short][1] + 0.15)))
    raw_cands.append((0.0, dur))

    candidates: list[tuple[float, float]] = []
    seen = set()
    for t0, t1 in raw_cands:
        key = (round(t0, 2), round(t1, 2))
        if key not in seen and (t1 - t0) >= 4.0:
            seen.add(key)
            candidates.append((t0, t1))
    if not candidates:
        candidates = [(0.0, dur)]
    return segs, candidates, dur


def extract_pvqd_vowel_a(
    y: np.ndarray, sr: int, segs: list[tuple[float, float]], cs0: float, cs1: float
) -> tuple[np.ndarray | None, float, float]:
    """Identify sustained /a/ segment outside sentence window [cs0, cs1] via F1 - 0.35*F2."""
    vowel_cands = []
    for t0, t1 in segs:
        pieces = []
        if t0 < cs0:
            pieces.append((t0, min(t1, cs0)))
        if t1 > cs1:
            pieces.append((max(t0, cs1), t1))
        for p0, p1 in pieces:
            if (p1 - p0) < 1.0:
                continue
            seg_y = y[int(round(p0 * sr)) : int(round(p1 * sr))]
            try:
                seg_snd = parselmouth.Sound(seg_y.astype(np.float64), sampling_frequency=float(sr))
                form = call(seg_snd, "To Formant (burg)", 0.0, 5, 5500.0, 0.025, 50.0)
                f1 = float(call(form, "Get quantile", 1, 0.0, 0.0, "Hertz", 0.5))
                f2 = float(call(form, "Get quantile", 2, 0.0, 0.0, "Hertz", 0.5))
                a_score = f1 - 0.35 * f2
            except Exception:
                a_score = -999.0
            vowel_cands.append((a_score, p0, p1))

    vowel_a = None
    va_start = float("nan")
    va_end = float("nan")
    if vowel_cands:
        vowel_cands.sort(reverse=True)
        _, vt0, vt1 = vowel_cands[0]
        pad = 0.08 * (vt1 - vt0)
        va_start = float(vt0 + pad)
        va_end = float(vt1 - pad)
        vowel_a = y[int(round(va_start * sr)) : int(round(va_end * sr))]
    return vowel_a, va_start, va_end


def segment_pvqd_audio(
    y: np.ndarray, sr: int, aligner: Any
) -> dict[str, Any]:
    """Separate PVQD recordings into sentence window [cs_start, cs_end], aligned words, and sustained /a/."""
    segs, candidates, dur = find_pvqd_candidates(y, sr)

    best_words = None
    best_score = -1.0
    best_span = (0.0, dur)
    for t0, t1 in candidates:
        s0, s1 = int(round(t0 * sr)), int(round(t1 * sr))
        words, sc = aligner.align_words(y[s0:s1], sr, PVQD_WORDS, t_offset=t0)
        span_dur = words[-1]["end"] - words[0]["start"] if words else 99.0
        eff = sc - (0.25 if span_dur > 24.0 else 0.0)
        if eff > best_score:
            best_score = eff
            best_words = words
            best_span = (max(0.0, words[0]["start"] - 0.15), min(dur, words[-1]["end"] + 0.15))
        if best_score >= 0.65 and span_dur <= 24.0:
            break

    cs0, cs1 = best_span
    vowel_a, va_start, va_end = extract_pvqd_vowel_a(y, sr, segs, cs0, cs1)

    return {
        "cs_audio": y[int(round(cs0 * sr)) : int(round(cs1 * sr))],
        "cs_start": cs0,
        "cs_end": cs1,
        "words": best_words or [],
        "align_score": best_score,
        "vowel_a": vowel_a,
        "vowel_a_start": va_start,
        "vowel_a_end": va_end,
    }


def find_avfad_trial_chunks(y: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """
    Split AVFAD repeated CAPE-V sentence WAVs (typically 3 spoken repetitions per file)
    into individual utterance windows using Parselmouth silence segmentation.
    """
    dur = len(y) / sr
    if dur < 1.2:
        return [(0.0, dur)] if dur >= 0.4 else []
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
    tg = call(snd, "To TextGrid (silences)", 100.0, 0.0, -28.0, 0.18, 0.08, "silent", "sounding")
    n_int = int(call(tg, "Get number of intervals", 1))
    raw: list[tuple[float, float]] = []
    for i in range(1, n_int + 1):
        if str(call(tg, "Get label of interval", 1, i)).strip() == "sounding":
            a = float(call(tg, "Get start time of interval", 1, i))
            b = float(call(tg, "Get end time of interval", 1, i))
            if (b - a) >= 0.35:
                raw.append((max(0.0, a - 0.05), min(dur, b + 0.05)))
    if not raw:
        return [(0.0, dur)]
    merged: list[tuple[float, float]] = []
    for a, b in raw:
        if merged and (a - merged[-1][1] < 0.45) and ((b - a < 1.05) or (merged[-1][1] - merged[-1][0] < 1.05)):
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    out = [(a, b) for a, b in merged if (b - a) >= 0.85]
    return out or [(0.0, dur)]


def extract_target_spans(aligned_words: list[dict[str, Any]], targets: list[TargetVCV]) -> list[dict[str, Any]]:
    """Convert aligned word/char spans into coarse VCV consonant intervals."""
    out = []
    for t in targets:
        if t.word_idx >= len(aligned_words):
            continue
        w_info = aligned_words[t.word_idx]
        chars = w_info["chars"]
        if t.char_in_word >= len(chars):
            continue
        c_span = chars[t.char_in_word]
        # Include adjacent char if digraph/geminate ('ss', 'tt', 'qu')
        c_start = c_span["start"]
        c_end = c_span["end"]
        if t.char_in_word + 1 < len(chars) and chars[t.char_in_word + 1]["char"] == c_span["char"]:
            c_end = chars[t.char_in_word + 1]["end"]
        out.append(
            {
                "token_id": t.token_id,
                "word": t.word,
                "consonant": t.consonant,
                "manner": t.manner,
                "boundary": t.boundary,
                "c_start": c_start,
                "c_end": c_end,
                "word_score": w_info["score"],
            }
        )
    return out
