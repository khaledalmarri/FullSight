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
const COMMIT = "<COMMIT-HASH>"; // fill in after the final commit is pushed
const MODEL_URL = "<HF-MODEL-URL>"; // fill in after uploading the selected checkpoint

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
  children: [new TextRun({ text: "Full Sight: Adapting Speech Recognition to Emirati–English Code-Switching for a Multilingual Meeting Assistant", font: FONT, size: 32, bold: true })],
}));
body.push(new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 0, after: 120 },
  children: [new TextRun({ text: "Khaled AlMarri", font: FONT, size: BODY })],
}));

body.push(H1("Abstract"));
body.push(P("UAE government meetings mix Emirati Arabic, Modern Standard Arabic (MSA) and English; off-the-shelf speech recognition (ASR) handles this code-switching poorly, and every transcript-dependent output inherits its errors. Full Sight is a local meeting assistant that ingests Arabic and English documents, captions and translates speech live, answers questions with citations, and produces approved bilingual text and audio summaries. To test whether adapting ASR to Emirati speech improves these outputs, I fine-tuned Whisper models on the Mixat Emirati–English corpus with a development-set acceptance gate and evaluated on the complete, podcast-disjoint Mixat test set (1,584 clips, 5.9 h). The selected model, Whisper Large-v3 Turbo with a decoder-only fine-tune on joined clips, lowers WER from 27.9% to 20.2% (−7.7 points, episode-bootstrap 95% CI [−10.1, −4.8]), keeps 73.5% of English words in Latin script instead of 24.6%, and raises caption-translation chrF against a human-transcript reference from 65.6 to 69.5 (+3.9 [+2.7, +4.9]). It also beats Cohere Transcribe Arabic by 7.5 WER points."));

// 1
body.push(H1("1. Motivation and objectives"));
body.push(P("A single UAE government meeting routinely moves between Emirati dialect, MSA and English technical terms. Generic ASR translates or transliterates the English terms, or loops on dialectal speech, and the errors propagate: a lost product name breaks retrieval, a wrong number corrupts a summary, a misread phrase assigns an action to the wrong person. The intended users are organizers and participants who need captions in their own language, evidence-backed answers and a trustworthy record; because documents and audio may be sensitive, the system must run locally."));
body.push(P("The objectives were to (1) build a local pipeline for the whole meeting cycle (document ingestion, cross-lingual retrieval, bilingual agendas, live translated captions, cited question answering, reviewed bilingual summaries with speech synthesis); (2) adapt ASR to Emirati–English speech without test data leaking into training or model selection; and (3) measure whether adaptation improves recognition, especially of code-switched speech, and a downstream NLP output."));

// 2
body.push(H1("2. Deliverables"));
body.push(P(`**Code repository:** [${REPO}](${REPO}), submitted commit \`${COMMIT}\`. The repository contains the FastAPI backend (\`full_sight/\`), the Next.js web application (\`frontend/\`), the data preparation, training and evaluation scripts (\`scripts/\`), tests, and every result file cited here under \`data/experiments/\`. Setup and reproduction steps are in \`README.md\` and \`docs/MIXAT_TRAINING.md\`.`));
body.push(P(`**Models:** the selected checkpoint, Whisper Large-v3 Turbo fine-tuned on Mixat (decoder-only, joined clips): [${MODEL_URL}](${MODEL_URL}). Base models are public on Hugging Face: \`openai/whisper-large-v3-turbo\`, \`openai/whisper-small\`, \`Qwen/Qwen3-4B-Instruct-2507\`, \`intfloat/multilingual-e5-small\`.`));
body.push(P("**Data:** Mixat [1] via the PolyWER release [`sqrk/mixat-tri`](https://huggingface.co/datasets/sqrk/mixat-tri), pinned to revision `ea2f4bb` (CC BY-NC-SA 4.0); `scripts/prepare_mixat.py` rebuilds the manifest. Per-clip hypotheses for every system, the split report and the error analysis are committed as JSONL and Markdown."));

// 3
body.push(H1("3. Methods and implementation"));
body.push(H2("3.1 System pipeline"));
body.push(P("Documents (.docx, .pdf, .pptx) are parsed with page or slide locators, with Tesseract OCR for scanned pages. Passages and committed transcript segments share one index embedded with multilingual-E5-small [5], so an Arabic question can retrieve an English passage without translation. Host microphone and meeting audio are transcribed in a streaming loop with a local-agreement commit rule [6] and a repeated-token filter. A 4-bit Qwen3-4B-Instruct model [4], run with MLX on the laptop, drafts the bilingual agenda, translates each committed segment into the participant's caption language, answers questions only from retrieved evidence above a similarity threshold (otherwise it replies that the answer is unavailable), and writes MSA and English summaries whose figures are checked against the transcript; audio is synthesized only after a human approves the text. The application is a FastAPI service with a Next.js front end."));
body.push(H2("3.2 Data and preparation"));
body.push(P("Mixat contains Emirati–English podcast speech with verbatim transcripts that keep English words in Latin script. Its official train split (podcast *The Direction*) and test split (*Think With Hessa*) were kept as released. Preparation uses the `transcript` field, strips bracketed annotations, resamples to 16 kHz mono, and removes empty, sub-0.2 s, over-30 s and duplicate clips. Two training episodes (*TheDirection_6*, *TheDirection_7*) were held out as the development set used for every model-selection decision, so the test set was used only for final reporting. For the selected recipe, consecutive utterances from the same episode were joined into clips of up to 20 s (3,256 training utterances became 2,094 clips), closer to the long-form audio Whisper sees in a meeting."));
body.push(H2("3.3 ASR adaptation and model selection"));
body.push(P("Whisper [2] was chosen because it is multilingual, handles mixed-script output, and runs locally. Whisper Small was fully fine-tuned for one predeclared epoch (learning rate 1e-5, batch 8, seed 13). For Large-v3 Turbo the encoder was frozen and only the decoder trained (172 M of 809 M parameters; 2 epochs, learning rate 1e-5, batch 8, seed 13). Freezing the encoder keeps acoustic robustness while the decoder learns Emirati vocabulary and the convention of writing English in Latin script. A predeclared gate accepted a candidate only if it cut development WER by at least 25% relative **and** truncated at most 4% of transcripts. The joined decoder fine-tune (dev WER 75.4% to 52.1%, 3.3% truncated) was accepted; the single-clip variant and LoRA variants on Large-v3 cut WER further but truncated too many transcripts (Appendix A)."));
body.push(H2("3.4 Changes from the proposal"));
body.push(P("The proposal compared original and adapted Whisper Small, but unadapted Turbo was already as accurate as adapted Small, so Turbo became the main comparison and Cohere Transcribe Arabic was added as an Arabic-specialized baseline. Speech synthesis moved from a cloud API to local engines so summaries never leave the device. The annotated meeting set is incomplete: three scripted meetings are recorded and transcribed by both ASR arms, but their references are not yet verified, so they are not scored. Without human annotators, downstream impact is measured automatically through translation. Diarization is integrated but not evaluated, and Mixat has no MSA-only or English-only test clips."));

// 4
body.push(H1("4. Evaluation and results"));
body.push(H2("4.1 Evaluation data adequacy and separation"));
body.push(P("**Relevance and coverage.** Mixat is, to my knowledge, the only public corpus of natural Emirati Arabic with English code-switching and verbatim mixed-script transcripts, exactly the phenomenon that breaks generic ASR. The full test set is used: 1,584 clips, 5.86 h, 14 episodes, with 768 Emirati-only and 816 code-switched clips, 2,418 English words and 633 clips containing numbers. **Size.** The training data (3,722 clips, 8.97 h) is small, which is why the larger model was adapted with a frozen encoder. **Quality.** References are human transcripts; scoring lower-cases, strips punctuation and folds Arabic orthographic variants (e.g. أ/ا, ة/ه) on both sides, so WER reflects words rather than spelling. **Separation.** Train and test come from different podcasts, so hosts and recording conditions differ; `scripts/check_splits.py` confirms zero shared episodes, zero identical audio (PCM SHA-256) and zero test transcripts identical to a training transcript. **Limits:** podcast speech is not meeting audio, and Mixat releases no speaker IDs, so speaker disjointness beyond the podcast boundary cannot be verified."));
body.push(H2("4.2 Metrics and main results"));
body.push(P("All systems decode the same clips in float16. Besides WER and CER, I report English words kept in Latin script, since translated English breaks search and citations. 95% CIs use an episode-level bootstrap (10,000 resamples). For downstream impact, each ASR output is translated by the production step and scored by chrF [3] against translation of the human transcript."));

body.push(Caption("**Table 1.** Full Mixat test set (1,584 clips), in %. English kept: recall of English words in Latin script. Loops: clips with more insertions than reference words. chrF: translation vs reference."));
body.push(table(
  ["System", "WER", "CER", "WER Emirati", "WER code-sw.", "English kept", "Loops", "chrF"],
  [
    ["Whisper Small", "66.3", "42.9", "53.7", "77.1", "10.4", "56", "51.7"],
    ["Whisper Small + Mixat (full FT)", "27.6", "10.9", "25.8", "29.2", "72.4", "1", "62.9"],
    ["Whisper Large-v3 Turbo", "27.9", "14.8", "21.5", "33.5", "24.6", "7", "65.6"],
    ["Cohere Transcribe Arabic", "27.7", "11.8", "24.3", "30.6", "42.1", "2", "70.2"],
    ["Turbo + Mixat (decoder, joined)", "20.2", "7.0", "17.6", "22.5", "73.5", "2", "69.5"],
  ],
  [30, 8, 8, 10, 10, 10, 9, 11],
  { boldRows: [4] },
));
body.push(gap());
body.push(P("Adaptation helps both sizes. For Small it removes the repetition loops behind most base errors (56 runaway clips to 1), cutting WER by 38.7 points [−47.8, −29.3]. For Turbo the paired change is −7.7 points [−10.1, −4.8] (988 clips better, 286 worse), largest on code-switched speech (33.5% to 22.5%). The most practical change is English terms: base Turbo keeps a quarter in Latin script, the adapted model nearly three quarters. The adapted Turbo also beats Cohere Transcribe Arabic by 7.5 WER points [5.0, 9.5]. The gain carries downstream: translation chrF rises by 3.9 [+2.7, +4.9]. Cohere reaches a similar chrF despite higher WER because translation absorbs its Arabic renderings of English terms; search and citations need the original terms, so the adapted Turbo is preferable. The development-rejected variant is not significantly different on test (+1.6 [−1.1, +3.9]; Appendix B)."));
body.push(H2("4.3 Error analysis"));
body.push(P("The error analysis compares base Turbo with the text-filtered adapted variant, which matches the selected model on test (Table B1). Substitutions dominate (15.1% of reference words) while deletions fell from 6.6% to 2.6%. Examples chosen by fixed rule show the largest gains where the base model looped: a code-switched clip with 112 errors in 18 words drops to 1, keeping *regulate your nervous system* verbatim. Regressions show the residual risk: one clip loops (416 insertions in 24 words; the selected model transcribes it correctly) and several end early, the failure modes the gate screens for. Remaining substitutions are mostly dialectal forms (e.g. يالسة / يستسوي). On English benchmarks, Mixat adaptation of the Large-v3 decoder does not harm recognition (AMI 20.2% to 17.0%, LibriSpeech 1.7% to 2.0%; Appendix B)."));
body.push(H2("4.4 Other components"));
body.push(P("On small development sets (Appendix C), Qwen3-4B answered 94% of 24 document questions with valid citations, tying a 26B model at under a quarter of the memory; OCR word F1 is 93.8% (English) and 71.5% (Arabic); a TTS-to-ASR round trip gives 6.9% (English) and 9.9% (MSA) WER."));

// 5
body.push(H1("5. Conclusion"));
body.push(P("Full Sight shows that a bilingual meeting pipeline can run locally and that adapting the speech model matters most for Emirati–English meetings. A decoder-only fine-tune of Whisper Large-v3 Turbo on 9 hours of Mixat, chosen by a predeclared development gate, cuts WER on the full podcast-disjoint test set from 27.9% to 20.2%, keeps English terms three times as often, beats a dedicated Arabic ASR system, and significantly improves caption translation. Limitations: evaluation uses podcast rather than meeting audio, speaker disjointness cannot be verified, and meeting-level measures (summary facts, action owners, diarization, latency) await the verified meeting set, which is the next step."));

// References
body.push(H1("References"));
const refs = [
  "[1] M. A. Al Ali and H. Aldarmaki, “Mixat: A Data Set of Bilingual Emirati-English Speech,” in *Proc. SIGUL Workshop @ LREC-COLING*, 2024.",
  "[2] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey and I. Sutskever, “Robust Speech Recognition via Large-Scale Weak Supervision,” in *Proc. ICML*, 2023.",
  "[3] M. Popović, “chrF: character n-gram F-score for automatic MT evaluation,” in *Proc. WMT*, 2015.",
  "[4] Qwen Team, “Qwen3 Technical Report,” arXiv:2505.09388, 2025.",
  "[5] L. Wang et al., “Multilingual E5 Text Embeddings: A Technical Report,” arXiv:2402.05672, 2024.",
  "[6] D. Macháček, R. Dabre and O. Bojar, “Turning Whisper into Real-Time Transcription System,” in *Proc. IJCNLP-AACL: System Demonstrations*, 2023.",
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
body.push(Caption("**Table A2.** Development gate (accept if dev WER improves ≥ 25% relative and ≤ 4% of transcripts are cut short). Dev WER is on The Direction episodes and is not comparable in level with test WER."));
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
    ["Cohere Transcribe Arabic vs Turbo + Mixat", "+7.49 [+4.99, +9.50]", "+4.87 [+3.30, +6.22]", "343 / 1,060"],
    ["Cohere Arabic vs Cohere general", "−28.42 [−31.52, −24.49]", "−23.25 [−25.86, −20.00]", "1,385 / 129"],
    ["Small + Mixat float16 vs float32", "−0.01 [−0.04, +0.03]", "+0.01 [0.00, +0.03]", "16 / 16"],
  ],
  [34, 25, 25, 16],
));
body.push(gap());
body.push(Caption("**Table B2.** Error profile (rates per reference word, %) and English words kept in Latin script."));
body.push(table(
  ["System", "WER", "Sub", "Del", "Ins", "English kept"],
  [
    ["Whisper Small", "66.3", "33.7", "13.7", "18.9", "10.7"],
    ["Whisper Small + Mixat", "27.6", "20.1", "5.5", "2.0", "75.3"],
    ["Whisper Large-v3 Turbo", "27.9", "18.9", "6.6", "2.5", "25.0"],
    ["Turbo + Mixat (text-filtered)", "20.2", "15.1", "2.6", "2.5", "76.8"],
    ["Cohere Transcribe Arabic", "27.7", "20.7", "4.6", "2.5", "43.5"],
  ],
  [40, 12, 12, 12, 12, 12],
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
body.push(Caption("**Table B4.** Downstream translation of ASR output vs translation of the human transcript (chrF, 95% CI)."));
body.push(table(
  ["ASR system", "chrF [95% CI]", "Δ vs Turbo [95% CI]", "Numbers kept", "English terms kept"],
  [
    ["Whisper Small", "51.7 [48.5, 54.7]", "−13.8 [−15.6, −12.2]", "72%", "44.7%"],
    ["Whisper Small + Mixat", "62.9 [61.5, 64.4]", "−2.7 [−3.5, −2.0]", "64%", "73.6%"],
    ["Whisper Large-v3 Turbo", "65.6 [63.8, 67.4]", "—", "88%", "61.4%"],
    ["Turbo + Mixat (joined)", "69.5 [68.5, 70.5]", "+3.9 [+2.7, +4.9]", "96%", "77.2%"],
    ["Cohere Transcribe Arabic", "70.2 [68.9, 71.8]", "+4.6 [+3.8, +5.4]", "84%", "70.2%"],
  ],
  [30, 18, 20, 14, 18],
  { boldRows: [3] },
));
body.push(gap());
body.push(P("Numbers kept is measured over only 25 clips, so differences of one or two clips are not meaningful."));

body.push(H1("Appendix C. Supporting components"));
body.push(Caption("**Table C1.** Language-model screening (developer-written development set: 24 questions, 3 code-switched transcripts, 15 Emirati sentences; MLX 4-bit; temperature 0.2)."));
body.push(table(
  ["Metric", "Qwen3-4B", "Gemma 4 E2B", "Gemma 4 E4B", "Gemma 4 26B-A4B"],
  [
    ["Document QA correct", "94%", "83%", "89%", "94%"],
    ["Summary: actions found", "91%", "94%", "64%", "73%"],
    ["Summary: owners right", "74%", "86%", "100%", "100%"],
    ["Unsupported numbers per run", "0", "2", "0", "0"],
    ["Translation chrF EN / MSA", "64.9 / 61.0", "84.7 / 59.2", "76.5 / 68.7", "74.8 / 72.2"],
    ["Peak memory", "3.5 GB", "3.5 GB", "5.2 GB", "15.5 GB"],
  ],
  [30, 17, 17, 17, 19],
));
body.push(gap());
body.push(P("Qwen3-4B was kept as the default because it fits beside the ASR model in memory, finds more actions than the larger Gemma models (including actions with no owner), and, unlike Gemma E2B, never altered a figure. Running the comparison exposed a citation-parsing bug that had discarded valid answers (Qwen QA rose from 11% to 94% after the fix) and a summary number-checker that misread timestamps; both were fixed in the production code."));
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
body.push(Caption("**Table C3.** Spoken-summary fidelity: OmniVoice synthesis transcribed back by the adapted Turbo model (upper bound on TTS error)."));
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
