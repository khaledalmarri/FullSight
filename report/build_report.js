// Builds the ANLP final report (report/FullSight_Final_Report.docx).
// Run: NODE_PATH=<dir containing docx> node report/build_report.js
// Formatting follows the course brief: A4, 2.5 cm margins, Times New Roman 12 pt
// justified, 1.15 line spacing, 0/6 pt paragraph spacing, headings 14/12 pt bold.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType,
  AlignmentType, BorderStyle, Footer, PageNumber, ExternalHyperlink, ShadingType,
  LineRuleType, PageBreak,
} = require("docx");

const FONT = "Times New Roman";
const BODY = 24; // half-points: 12 pt
const SMALL = 20; // 10 pt
const TABLE_W = 9071; // A4 width minus 2 x 2.5 cm, in DXA
const REPO = "https://github.com/khaledalmarri/FullSight";
const COMMIT = "ee6c90603c9c83cc36597b4e4f118b5ca5cb8406"; // fill in after the final commit is pushed
const MODEL_URL = "https://huggingface.co/KhaledAlMarri/whisper-large-v3-turbo-mixat-emirati";
const COHERE_URL = "https://huggingface.co/KhaledAlMarri/cohere-transcribe-arabic-mixat-emirati";

// ---------- helpers ----------
// Inline markup: **bold**, *italic*, `code`, [text](url)
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))/g;
  let last = 0, m;
  const push = (t, o = {}) => t && out.push(new TextRun({ text: t, font: FONT, size: BODY, ...base, ...o }));
  while ((m = re.exec(text))) {
    push(text.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith("**")) push(tok.slice(2, -2), { bold: true });
    else if (tok.startsWith("`")) push(tok.slice(1, -1), { font: "Courier New", size: Math.max(SMALL, (base.size || BODY) - 2) });
    else if (tok.startsWith("[")) {
      const [, label, url] = tok.match(/\[([^\]]+)\]\(([^)]+)\)/);
      out.push(new ExternalHyperlink({ link: url, children: [new TextRun({ text: label, font: FONT, size: base.size || BODY, style: "Hyperlink", color: "1F4E9A", underline: {} })] }));
    } else push(tok.slice(1, -1), { italics: true });
    last = m.index + tok.length;
  }
  push(text.slice(last));
  return out;
}

const P = (text, opts = {}) => new Paragraph({ children: runs(text), alignment: AlignmentType.JUSTIFIED, ...opts });
const H1 = (text) => new Paragraph({ style: "Heading1", children: [new TextRun({ text, font: FONT, size: 28, bold: true })] });
const H2 = (text) => new Paragraph({ style: "Heading2", children: [new TextRun({ text, font: FONT, size: BODY, bold: true })] });
const Caption = (text) => new Paragraph({
  children: runs(text, { size: SMALL }),
  alignment: AlignmentType.LEFT,
  spacing: { before: 60, after: 60, line: 240, lineRule: LineRuleType.AUTO },
  keepNext: true,
});

const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(header, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const scale = TABLE_W / total;
  const w = widths.map((x) => Math.round(x * scale));
  w[w.length - 1] += TABLE_W - w.reduce((a, b) => a + b, 0);
  const cell = (text, i, isHead, bold, keep = true) => new TableCell({
    width: { size: w[i], type: WidthType.DXA },
    borders,
    shading: isHead ? { fill: "E7E6E6", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 30, bottom: 30, left: 70, right: 70 },
    children: [new Paragraph({
      children: runs(String(text), { size: SMALL, bold: isHead || bold }),
      alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
      spacing: { before: 0, after: 0, line: 240, lineRule: LineRuleType.AUTO },
      keepNext: keep,
    })],
  });
  const boldRows = new Set(opts.boldRows || []);
  return new Table({
    width: { size: TABLE_W, type: WidthType.DXA },
    columnWidths: w,
    rows: [
      new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, i, false, boldRows.has(ri), ri < rows.length - 1)) })),
    ],
  });
}
const gap = () => new Paragraph({ children: [], spacing: { before: 0, after: 60, line: 240 } });

// ---------- content ----------
const body = [];

body.push(new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 0, after: 120 },
  children: [new TextRun({ text: "Full Sight: An On-Premise Meeting Assistant for Emirati Arabic and English", font: FONT, size: 32, bold: true })],
}));
body.push(new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 0, after: 120 },
  children: [new TextRun({ text: "Khaled AlMarri", font: FONT, size: BODY })],
}));

body.push(H1("Abstract"));
body.push(P("Many UAE government entities are still not comfortable sending meeting recordings and internal documents to online AI services, even though their meetings, which switch between Emirati Arabic, Modern Standard Arabic (MSA) and English, are where an assistant would help most. Full Sight is an on-premise meeting assistant that runs entirely on local hardware. It prepares an agenda from the meeting documents, gives each participant live captions in their own language, answers questions with citations, and writes a bilingual summary with action items that a person approves. Everything depends on the transcript, so the core NLP work was adapting speech recognition to Emirati–English speech with the Mixat corpus, tested on a separate podcast. Fine-tuning only the decoder cut word error rate from 27.9% to 20.2% for Whisper Large-v3 Turbo and from 21.6% to 15.3% for Cohere Transcribe Arabic, now the default. English terms were kept far more often, and translations of the transcript moved measurably closer to translations of the human reference."));

// 1
body.push(H1("1. Motivation and objectives"));
body.push(P("The idea for Full Sight came from my own work. In meetings with government colleagues, people kept asking for an assistant that writes the minutes and pulls out who agreed to do what. The obstacle was trust: several entities are not ready to send internal discussions and documents to online AI services. When I described an on-premise version, where audio, documents and models never leave the organization's machines, more than five departments I work or meet with said they would use it."));
body.push(P("Language makes the problem harder. A typical meeting moves between Emirati dialect, MSA and English technical terms, sometimes within one sentence. Off-the-shelf speech recognition handles this badly: it translates or transliterates the English terms, or gets stuck repeating a phrase. Those errors spread: a lost product name breaks search, a wrong number ends up in the summary, and a misheard name assigns an action to the wrong person."));
body.push(P("My objectives were to (1) build an on-premise pipeline that covers the whole meeting, from documents and agenda to captions, questions and an approved summary with action items; (2) adapt speech recognition to Emirati–English speech without letting test data leak into training or model choice; and (3) check whether the adaptation improves the outputs people rely on, not just the error rate."));
body.push(P("**Out of scope.** The project stops at an accurate, approved meeting record. Next I plan **legal**, **financial** and **operational** review agents that read the same transcript and documents on the same local models and cite their evidence."));

// 2
body.push(H1("2. Deliverables"));
body.push(P(`**Code repository:** [${REPO}](${REPO}), submitted commit [${COMMIT}](${REPO}/commit/${COMMIT}). It holds the backend (\`full_sight/\`), web app (\`frontend/\`), data, training and evaluation scripts (\`scripts/\`) and every cited result (\`data/experiments/\`); setup is in \`README.md\`.`, { alignment: AlignmentType.LEFT }));
body.push(P(`**Models:** default speech model, Cohere Transcribe Arabic fine-tuned on Mixat: [${COHERE_URL}](${COHERE_URL}); gate-selected Whisper Large-v3 Turbo fine-tuned on Mixat: [${MODEL_URL}](${MODEL_URL}). The public base models are listed in \`README.md\`.`, { alignment: AlignmentType.LEFT }));
body.push(P("**Data:** Mixat [1] via [sqrk/mixat-tri](https://huggingface.co/datasets/sqrk/mixat-tri), revision `ea2f4bb` (CC BY-NC-SA 4.0); `scripts/prepare_mixat.py` rebuilds it. Per-clip outputs for every system are committed."));

// 3
body.push(H1("3. Methods and implementation"));
body.push(H2("3.1 System pipeline"));
body.push(P("Everything runs on one machine (here, an Apple M4 Max laptop). Full Sight extracts text from the meeting's Word, PDF or PowerPoint files, with Tesseract OCR [9] for scans, and indexes it with multilingual-E5 [5], so an Arabic question can find an English passage. A 4-bit Gemma 4 26B model [8] drafts a bilingual agenda linked to its sources (Qwen3-4B [4] takes its place on a 12 GB GPU). During the meeting, speech is transcribed in a streaming loop that only commits text once it is stable [6], and each committed line is translated into every participant's chosen language. Questions are answered only from retrieved evidence; if nothing relevant is found, the assistant says so instead of guessing. Afterwards it drafts MSA and English summaries with decisions and action items, checks every number against the transcript, and waits for a person to approve the text before OmniVoice [10] reads it aloud locally in a cloned voice."));
body.push(H2("3.2 Data and preparation"));
body.push(P("I trained and evaluated on Mixat [1], public Emirati–English podcast speech whose transcripts keep English words in Latin script, the way people actually write them. I kept the official split: training audio comes from *The Direction* and test audio from a different podcast, *Think With Hessa*. Preparation removes bracketed annotations, converts audio to 16 kHz mono, and drops empty, very short, over-30-second and duplicate clips. I held out two training episodes as a development set and made every model choice on it; Section 3.3 notes the one rule change. Because meetings are long-form, the final recipe joins consecutive utterances into clips of up to 20 seconds."));
body.push(H2("3.3 Adapting the speech model"));
body.push(P("I chose Whisper [2] because it is multilingual, writes mixed scripts and runs locally. Fine-tuned Whisper Small improved a lot, but untrained Whisper Large-v3 Turbo was already as accurate, so I moved to Turbo. With under nine hours of training audio, I froze Turbo's acoustic encoder and trained only the decoder (172 M of 809 M parameters, two epochs, learning rate 1e-5). This keeps its acoustic knowledge while it learns Emirati vocabulary and English spellings. Before training I fixed an acceptance rule: a candidate must cut development WER by at least 25% and cut short no more than 4% of transcripts, because a model that drops the end of a sentence can drop an action item. The joined-clip model passed (development WER 75.4% to 52.1%); variants with lower WER but more truncation were rejected (Appendix A). I then trained Cohere Transcribe Arabic [7] with the same recipe and budget, development episodes held out. It cut development WER only 13% (43.9% to 38.2%) because base Cohere already started far ahead (base Turbo: 72.0%). So, after this run and after seeing its test score, I revised the rule: among candidates that cut short at most 4% of transcripts, pick the lowest development WER. Cohere + Mixat wins (38.2% vs 46.6% for Turbo + Mixat, Table A3) and is the default."));
body.push(H2("3.4 Changes from the proposal"));
body.push(P("Turbo replaced Whisper Small; Cohere Transcribe Arabic [7], added as an outside baseline, became the default once fine-tuned, under a revised selection rule (Section 3.3); Gemma 4 26B replaced Qwen3-4B after a development screen (Appendix C); and speech synthesis moved from a cloud API to local OmniVoice [10] to suit the on-premise goal. Three recorded meetings are transcribed by both Whisper models, but their references are not yet verified, so I measure downstream impact through translation instead. Speaker diarization is built in but not evaluated. Mixat has no MSA label and its test split has no English-only clips, so those WERs are not reported. Caption latency, agenda quality and human ratings need real meetings and annotators, so they move to that study."));

// 4
body.push(H1("4. Evaluation and results"));
body.push(H2("4.1 Is the evaluation data adequate?"));
body.push(P("**Relevance.** To my knowledge, Mixat is the only public corpus of natural Emirati speech with English code-switching and verbatim mixed-script transcripts, exactly what breaks generic recognition. **Coverage and size.** I use the whole test set, not a sample: 1,584 clips (5.9 hours, 14 episodes), roughly half Emirati-only and half code-switched, with 2,418 English words and 633 clips containing numbers. Training is small (3,722 clips, 9 hours), hence frozen encoders. **Quality.** References are human transcripts. Before scoring I lower-case, remove punctuation and fold Arabic spelling variants (such as أ/ا and ة/ه) on both sides, so the score reflects words rather than spelling habits. **Separation.** Training and test come from different podcasts and hosts, and `scripts/check_splits.py` confirms there are no shared episodes, identical audio or identical transcripts across the split. **What it cannot show.** Podcasts are not meetings, and Mixat publishes no speaker IDs, so I cannot prove speaker separation beyond the podcast boundary."));
body.push(H2("4.2 Results"));
body.push(P("Besides word and character error rates, I count English words kept in Latin script, since a translated term is useless for search and citations. Confidence intervals resample whole episodes. To test downstream impact, I translate each system's output with Full Sight's caption translation and compare it, using chrF [3], with the translation of the human transcript."));

body.push(Caption("**Table 1.** Full Mixat test set (1,584 clips), in %. English kept: English words kept in Latin script. Loops: clips with more inserted words than reference words. chrF: translation vs reference. + Mixat: decoder fine-tuned on joined clips; Cohere + Mixat is retrained on all episodes (15.7% WER with development episodes held out)."));
body.push(table(
  ["System", "WER", "CER", "WER Emirati", "WER code-sw.", "English kept", "Loops", "chrF"],
  [
    ["Whisper Small", "66.3", "42.9", "53.7", "77.1", "10.4", "56", "51.7"],
    ["Whisper Small + Mixat (full FT)", "27.6", "10.9", "25.8", "29.2", "72.4", "1", "62.9"],
    ["Whisper Large-v3 Turbo", "27.9", "14.8", "21.5", "33.5", "24.6", "7", "65.6"],
    ["Cohere Transcribe Arabic", "21.6", "10.3", "17.8", "24.9", "42.1", "2", "70.2"],
    ["Turbo + Mixat", "20.2", "7.0", "17.6", "22.5", "73.5", "2", "69.5"],
    ["Cohere + Mixat", "15.3", "5.5", "12.9", "17.3", "68.7", "1", "72.9"],
  ],
  [30, 8, 8, 10, 10, 10, 9, 11],
  { boldRows: [4, 5] },
));
body.push(gap());
body.push(P("Whisper Small fell from 66.3% to 27.6% WER, mostly by no longer looping. Turbo fell by 7.7 points (95% CI 4.8 to 10.1), most on code-switched speech, and kept almost three quarters of English terms instead of a quarter. Base Cohere Transcribe Arabic was level with adapted Turbo (+1.4, CI −1.0 to 3.0); the same fine-tune cut it by 6.4 points (5.5 to 7.1) to 15.3%, 5.0 points (3.8 to 7.1) below adapted Turbo. Against base Turbo, translation chrF rose 3.9 points (2.7 to 4.9) with adapted Turbo and 7.4 (6.4 to 8.4) with fine-tuned Cohere. Cohere performed better on development and test data alike. Turbo keeps slightly more English terms (73.5% vs 68.7%) and has the word timings Cohere lacks for word-by-word captions."));
body.push(H2("4.3 Error analysis"));
body.push(P("Examples were chosen by a fixed rule (largest change first). Turbo's biggest wins are clips where the base model looped: one code-switched clip went from 112 errors in 18 words to one, keeping *regulate your nervous system* exactly. Most remaining errors are substitutions, often dialect words spelled differently (e.g. يالسة / يستسوي), plus a few clips that stop early or loop, the failures the acceptance rule screens for (Appendix B). Adaptation did not hurt English: on AMI [11], EdAcc [12] and LibriSpeech [13] the adapted Large-v3 decoder stays close to or better than the original."));
body.push(H2("4.4 Other components"));
body.push(P("On small development sets (Appendix C), Gemma 4 26B [8] translated captions about ten chrF points better than Qwen3-4B, and named every owner, but found fewer actions (82% vs 97%); at 15.5 GB it runs on the Mac, and Qwen3-4B on the 12 GB PC GPU. OCR recovers 94% of English words but 72% of Arabic, and OmniVoice summaries transcribed back give 7–10% WER, mostly numbers read as words."));

// 5
body.push(H1("5. Conclusion"));
body.push(P("Full Sight shows that a complete meeting assistant can run on one local machine. Fine-tuning only the decoder on nine hours of Emirati–English speech cut word errors by over a quarter for both Whisper Large-v3 Turbo and Cohere Transcribe Arabic and improved downstream translation; fine-tuned Cohere (15.3% WER) is the default. Next, I will score summaries and action items on real meetings and add the review agents."));

// References
body.push(H1("References"));
const refs = [
  "[1] M. A. Al Ali and H. Aldarmaki, “Mixat: A Data Set of Bilingual Emirati-English Speech,” in *Proc. SIGUL Workshop @ LREC-COLING*, 2024.",
  "[2] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey and I. Sutskever, “Robust Speech Recognition via Large-Scale Weak Supervision,” in *Proc. ICML*, 2023.",
  "[3] M. Popović, “chrF: character n-gram F-score for automatic MT evaluation,” in *Proc. WMT*, 2015.",
  "[4] Qwen Team, “Qwen3 Technical Report,” arXiv:2505.09388, 2025.",
  "[5] L. Wang et al., “Multilingual E5 Text Embeddings: A Technical Report,” arXiv:2402.05672, 2024.",
  "[6] D. Macháček, R. Dabre and O. Bojar, “Turning Whisper into Real-Time Transcription System,” in *Proc. IJCNLP-AACL: System Demonstrations*, 2023.",
  "[7] Cohere Labs, “cohere-transcribe-arabic-07-2026,” Hugging Face model card, 2026. [https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026)",
  "[8] Google DeepMind, “Gemma 4” instruction-tuned models (E2B, E4B, 26B-A4B), Hugging Face model cards, 2026; run as the 4-bit MLX conversions from mlx-community.",
  "[9] R. Smith, “An Overview of the Tesseract OCR Engine,” in *Proc. ICDAR*, 2007.",
  "[10] k2-fsa, “OmniVoice,” Hugging Face model card. [https://huggingface.co/k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice)",
  "[11] J. Carletta et al., “The AMI Meeting Corpus: A Pre-announcement,” in *Proc. MLMI*, 2005.",
  "[12] R. Sanabria et al., “The Edinburgh International Accents of English Corpus: Towards the Democratization of English ASR,” in *Proc. ICASSP*, 2023.",
  "[13] V. Panayotov, G. Chen, D. Povey and S. Khudanpur, “Librispeech: An ASR Corpus Based on Public Domain Audio Books,” in *Proc. ICASSP*, 2015.",
];
refs.forEach((r) => body.push(new Paragraph({ children: runs(r), alignment: AlignmentType.LEFT })));

// ---------- Appendices ----------
body.push(H1("Appendix A. Data splits and model-selection gate"));
body.push(Caption("**Table A1.** Mixat splits after preparation (`scripts/check_splits.py`)."));
body.push(table(
  ["Split", "Clips", "Hours", "Episodes", "Podcast", "Emirati", "Code-switched", "English"],
  [
    ["Train", "3,722", "8.97", "14", "The Direction", "2,325", "1,299", "98"],
    ["Test", "1,584", "5.86", "14", "Think With Hessa", "768", "816", "0"],
  ],
  [10, 10, 9, 10, 20, 11, 15, 10],
));
body.push(gap());
body.push(P("Leakage checks: 0 episodes in both splits; 0 identical audio clips across splits (PCM SHA-256); 0 test transcripts identical to a training transcript. Development episodes *TheDirection_6* and *TheDirection_7* were held out of all fine-tuning runs that used validation."));
body.push(Caption("**Table A2.** Original development gate for the Whisper models (accept if dev WER improves ≥ 25% relative and ≤ 4% of transcripts are cut short), scored before the Arabic-punctuation fix to the scorer, so levels are higher than in Table A3. Dev WER is on The Direction episodes and is not comparable in level with test WER."));
body.push(table(
  ["Base model", "Candidate", "Trainable params", "Dev WER", "Rel. gain", "Truncated", "Result"],
  [
    ["Large-v3 Turbo", "baseline", "—", "75.4%", "—", "2.7%", "—"],
    ["Large-v3 Turbo", "decoder (single clips)", "172 M", "50.7%", "32.8%", "6.0%", "rejected"],
    ["Large-v3 Turbo", "decoder, joined ≤ 20 s", "172 M", "52.1%", "31.0%", "3.3%", "accepted"],
    ["Large-v3 Turbo", "decoder, joined, text-filtered", "172 M", "61.9%", "18.0%", "0.7%", "rejected"],
    ["Large-v3", "baseline", "—", "72.5%", "—", "2.7%", "—"],
    ["Large-v3", "LoRA q,v", "16 M", "47.0%", "35.2%", "5.3%", "rejected"],
    ["Large-v3", "LoRA all linear", "115 M", "47.0%", "35.2%", "6.0%", "rejected"],
    ["Large-v3", "decoder", "907 M", "49.8%", "31.3%", "3.3%", "accepted"],
  ],
  [17, 30, 12, 10, 10, 12, 11],
  { boldRows: [2] },
));
body.push(gap());
body.push(Caption("**Table A3.** All final candidates on the same 150 development clips, current scorer (`data/experiments/cohere-dev-gate/`). Cohere + Mixat trained with the development episodes held out (RTX 4090)."));
body.push(table(
  ["Model", "Dev WER", "Truncated", "Gain vs own base", "Original rule", "Revised rule"],
  [
    ["Whisper Large-v3 Turbo", "72.0%", "2.7%", "—", "—", "—"],
    ["Turbo + Mixat (joined)", "46.6%", "3.3%", "35%", "accepted", "—"],
    ["Cohere Transcribe Arabic", "43.9%", "4.0%", "—", "—", "—"],
    ["Cohere + Mixat (joined)", "38.2%", "0.0%", "13%", "rejected", "selected"],
  ],
  [34, 13, 13, 14, 13, 13],
  { boldRows: [3] },
));
body.push(gap());
body.push(P("The original rule rejects Cohere + Mixat only on relative gain, because its base model already beats the adapted Whisper model. The revised rule, adopted after this run and after the Cohere test score was known, picks the lowest development WER among candidates that cut short at most 4% of transcripts. On the test set the held-out copy scores 15.7% WER and the deployed copy, retrained on all training episodes, 15.3%."));
body.push(P("A first run of the Turbo gate on the unfiltered development set had accepted the single-clip decoder variant. The gate was rerun after applying the training-side transcript filter to the development set; the joined variant was accepted. On test the two are not significantly different (Table B1), and the text-filtered variant, trained post hoc, scores 20.15% WER, also indistinguishable from the selected model."));

body.push(H1("Appendix B. Additional ASR results"));
body.push(Caption("**Table B1.** Paired differences on the full test set (A − B, WER points; negative = A better). 95% CIs from an episode bootstrap."));
body.push(table(
  ["Comparison (A vs B)", "ΔWER [95% CI]", "ΔCER [95% CI]", "Clips A better / worse"],
  [
    ["Small + Mixat vs Small", "−38.65 [−47.83, −29.32]", "−32.05 [−41.01, −22.65]", "1,327 / 160"],
    ["Turbo + Mixat (joined) vs Turbo", "−7.72 [−10.12, −4.75]", "−7.78 [−9.88, −5.66]", "988 / 286"],
    ["Turbo + Mixat (single clips) vs joined", "+1.60 [−1.08, +3.94]", "+1.70 [+0.41, +2.75]", "305 / 367"],
    ["Turbo + Mixat (text-filtered) vs joined", "−0.07 [−2.94, +2.60]", "−0.48 [−1.75, +0.96]", "287 / 320"],
    ["Cohere Transcribe Arabic vs Turbo + Mixat", "+1.40 [−0.98, +3.04]", "+3.23 [+1.61, +4.64]", "611 / 709"],
    ["Cohere Arabic vs Cohere general", "−30.23 [−33.47, −26.14]", "−23.75 [−26.42, −20.42]", "1,389 / 124"],
    ["Cohere + Mixat vs Cohere Transcribe Arabic", "−6.36 [−7.13, −5.49]", "−4.77 [−5.88, −3.69]", "883 / 256"],
    ["Cohere + Mixat vs Turbo + Mixat (joined)", "−4.96 [−7.08, −3.83]", "−1.55 [−2.55, −0.94]", "880 / 347"],
    ["Small + Mixat float16 vs float32", "−0.01 [−0.04, +0.03]", "+0.01 [0.00, +0.03]", "16 / 16"],
  ],
  [34, 25, 25, 16],
));
body.push(gap());
body.push(Caption("**Table B2.** Error profile (rates per reference word, %)."));
body.push(table(
  ["System", "WER", "Sub", "Del", "Ins"],
  [
    ["Whisper Small", "66.3", "33.7", "13.7", "18.9"],
    ["Whisper Small + Mixat", "27.6", "20.1", "5.5", "2.0"],
    ["Whisper Large-v3 Turbo", "27.9", "18.9", "6.6", "2.5"],
    ["Turbo + Mixat (joined)", "20.2", "14.8", "3.2", "2.2"],
    ["Cohere Transcribe Arabic", "21.6", "14.6", "4.6", "2.4"],
    ["Cohere + Mixat (joined)", "15.3", "11.5", "2.5", "1.3"],
  ],
  [44, 14, 14, 14, 14],
));
body.push(gap());
body.push(Caption("**Table B3.** English regression (WER %) on AMI, EdAcc and LibriSpeech samples."));
body.push(table(
  ["Model", "AMI", "EdAcc", "LibriSpeech"],
  [
    ["Whisper Small", "38.5", "32.8", "3.0"],
    ["Whisper Small + Mixat", "19.9", "34.9", "3.3"],
    ["Whisper Large-v3", "20.2", "19.6", "1.7"],
    ["Whisper Large-v3 + Mixat (decoder)", "17.0", "18.2", "2.0"],
  ],
  [46, 18, 18, 18],
));
body.push(gap());
body.push(Caption("**Table B4.** Downstream translation of ASR output vs translation of the human transcript (chrF, 95% CI). All translations by Gemma 4 26B, temperature 0."));
body.push(table(
  ["ASR system", "chrF [95% CI]", "Δ vs Turbo [95% CI]", "Numbers kept", "English terms kept"],
  [
    ["Whisper Small", "51.7 [48.5, 54.7]", "−13.8 [−15.6, −12.2]", "72%", "44.7%"],
    ["Whisper Small + Mixat", "62.9 [61.5, 64.4]", "−2.7 [−3.5, −2.0]", "64%", "73.6%"],
    ["Whisper Large-v3 Turbo", "65.6 [63.8, 67.4]", "—", "88%", "61.4%"],
    ["Turbo + Mixat (joined)", "69.5 [68.5, 70.5]", "+3.9 [+2.7, +4.9]", "96%", "77.2%"],
    ["Cohere Transcribe Arabic", "70.2 [68.9, 71.8]", "+4.6 [+3.8, +5.4]", "84%", "70.2%"],
    ["Cohere + Mixat (joined)", "72.9 [71.9, 74.2]", "+7.4 [+6.4, +8.4]", "80%", "78.3%"],
  ],
  [30, 18, 20, 14, 18],
  { boldRows: [3, 5] },
));
body.push(gap());
body.push(P("Numbers kept is measured over only 25 clips, so differences of one or two clips are not meaningful."));

body.push(H1("Appendix C. Supporting components"));
body.push(Caption("**Table C1.** Language-model screening with the submitted code, 7 December 2026 (developer-written development set: 3 code-switched meeting transcripts summarised 3 times each, 15 Emirati sentences; document questions and agenda on the one topic whose documents are still available, 8 questions; MLX 4-bit; temperature 0.2). `data/experiments/llm-compare-2026-12-07/`."));
body.push(table(
  ["Metric", "Qwen3-4B", "Gemma 4 26B-A4B"],
  [
    ["Document QA correct / declines right", "100% / 100%", "100% / 100%"],
    ["Summary: decisions found", "100%", "100%"],
    ["Summary: actions found", "97%", "82%"],
    ["Summary: owners right", "83%", "100%"],
    ["Summary: deadlines right", "100%", "100%"],
    ["Unsupported numbers per run", "0", "0"],
    ["Translation chrF EN / MSA", "65.0 / 60.6", "74.3 / 71.0"],
    ["Agenda items valid", "80%", "100%"],
    ["Seconds per caption translation", "0.49", "0.63"],
    ["Peak memory", "3.4 GB", "15.5 GB"],
  ],
  [46, 27, 27],
));
body.push(gap());
body.push(P("Gemma 4 26B is the default on the Mac: translation reaches every participant's captions, and it gained about ten chrF points, named every owner and drafted only valid agenda items. Qwen3-4B found more actions, including ones with no owner, and fits a 12 GB GPU, so it is the PC default. An earlier screen in October, on all three topics and with two smaller Gemma 4 models, gave the same ranking (`data/experiments/llm-compare/`); running it exposed a citation-parsing bug that had discarded valid answers (Qwen QA rose from 11% to 94% after the fix) and a summary number-checker that misread timestamps, both fixed in the production code."));
body.push(Caption("**Table C2.** OCR on simulated scans (Tesseract `ara+eng`, 200 dpi; degraded = grey, ±1° skew, blur, noise, JPEG q55)."));
body.push(table(
  ["Script", "Condition", "Pages", "CER", "Word recall", "Word F1"],
  [
    ["Arabic", "clean", "33", "37.1%", "66.5%", "71.5%"],
    ["Arabic", "degraded", "33", "44.4%", "56.2%", "61.3%"],
    ["Latin", "clean", "38", "32.6%", "92.0%", "93.8%"],
    ["Latin", "degraded", "38", "35.3%", "91.7%", "93.6%"],
  ],
  [18, 18, 14, 16, 17, 17],
));
body.push(gap());
body.push(P("CER is inflated by reading order on multi-column slides; word recall and F1 are order-free and are what retrieval depends on."));
body.push(Caption("**Table C3.** Spoken-summary fidelity: OmniVoice [10] synthesis in the author's cloned voice, transcribed back by adapted Turbo (text-filtered variant), so an upper bound on TTS error."));
body.push(table(
  ["Language", "Sentences", "WER", "Mean CER", "Numbers kept as digits"],
  [
    ["English", "15", "6.9%", "7.5%", "7 / 14"],
    ["MSA Arabic", "15", "9.9%", "10.1%", "0 / 9"],
  ],
  [24, 16, 16, 18, 26],
));
body.push(gap());
body.push(P("Most residual errors are numbers that were spoken correctly but transcribed back as words (“14” heard as “fourteen”), so the true synthesis error is lower than shown."));

// ---------- document ----------
const doc = new Document({
  creator: "Khaled AlMarri",
  title: "Full Sight — ANLP Final Report",
  styles: {
    default: {
      document: {
        run: { font: FONT, size: BODY },
        paragraph: { spacing: { before: 0, after: 120, line: 276, lineRule: LineRuleType.AUTO } },
      },
    },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true },
        paragraph: { spacing: { before: 240, after: 120, line: 276, lineRule: LineRuleType.AUTO }, keepNext: true, keepLines: true, outlineLevel: 0, alignment: AlignmentType.LEFT } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: BODY, bold: true },
        paragraph: { spacing: { before: 240, after: 120, line: 276, lineRule: LineRuleType.AUTO }, keepNext: true, keepLines: true, outlineLevel: 1, alignment: AlignmentType.LEFT } },
    ],
  },
  sections: [{
    properties: {
      page: {
        size: { width: 11906, height: 16838 },
        margin: { top: 1417, bottom: 1417, left: 1417, right: 1417, header: 709, footer: 709 },
      },
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.RIGHT, spacing: { before: 0, after: 0 },
          children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: BODY })],
        })],
      }),
    },
    children: body,
  }],
});

const out = path.join(__dirname, "FullSight_Final_Report.docx");
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out); });
