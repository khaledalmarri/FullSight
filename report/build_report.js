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
const MODEL_URL = "https://huggingface.co/KhaledAlMarri/whisper-large-v3-turbo-mixat-emirati"; // fill in after uploading the selected checkpoint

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
body.push(P("Many UAE government entities are still not comfortable sending meeting recordings and internal documents to online AI services, even though their meetings, which switch between Emirati Arabic, Modern Standard Arabic (MSA) and English, are where an assistant would help most. Full Sight is an on-premise meeting assistant that runs entirely on local hardware. It prepares an agenda from the meeting documents, gives each participant live captions in their own language, answers questions with citations, and writes a bilingual summary with action items that a person approves. Everything depends on the transcript, so the core NLP work was adapting Whisper Large-v3 Turbo to Emirati–English speech with the Mixat corpus, tested on a separate podcast. Word error rate fell from 27.9% to 20.2%, English terms were kept in their original form three times as often, and translations of the transcript became measurably closer to translations of the human reference."));

// 1
body.push(H1("1. Motivation and objectives"));
body.push(P("The idea for Full Sight came from my own work. In meetings with government colleagues, people kept asking for an assistant that writes the minutes and pulls out who agreed to do what. The obstacle was never the idea; it was trust. Several entities are still not ready to send internal discussions and documents to online AI services. When I described an on-premise version, where the audio, documents and models never leave the organization's own machines, more than five departments I work or meet with said they would like to use it."));
body.push(P("Language makes the problem harder. A typical meeting moves between Emirati dialect, MSA and English technical terms, sometimes within one sentence. Off-the-shelf speech recognition handles this badly: it translates or transliterates the English terms, or gets stuck repeating a phrase. Those errors spread: a lost product name breaks search, a wrong number ends up in the summary, and a misheard name assigns an action to the wrong person."));
body.push(P("My objectives were to (1) build an on-premise pipeline that covers the whole meeting, from documents and agenda to captions, questions and an approved summary with action items; (2) adapt speech recognition to Emirati–English speech without letting test data leak into training or model choice; and (3) check whether the adaptation improves the outputs people rely on, not just the error rate."));
body.push(P("**Out of scope.** This project stops at an accurate, approved record of the meeting. The next step I plan is a set of review agents that read the same transcript and documents through different lenses: a **legal** agent that flags commitments and compliance risks, a **financial** agent that checks costs and budget implications, and an **operational** agent that looks at feasibility, resources and timelines. They will run on the same local models and keep the same rule of citing their evidence."));

// 2
body.push(H1("2. Deliverables"));
body.push(P(`**Code repository:** [${REPO}](${REPO}), submitted commit [${COMMIT}](${REPO}/commit/${COMMIT}). It holds the backend (\`full_sight/\`), web app (\`frontend/\`), data, training and evaluation scripts (\`scripts/\`) and every cited result (\`data/experiments/\`); setup is in \`README.md\`.`));
body.push(P(`**Models:** the selected checkpoint, Whisper Large-v3 Turbo fine-tuned on Mixat: [${MODEL_URL}](${MODEL_URL}). Base models are public on Hugging Face: \`openai/whisper-large-v3-turbo\`, \`openai/whisper-small\`, \`Qwen/Qwen3-4B-Instruct-2507\`, \`intfloat/multilingual-e5-small\`.`));
body.push(P("**Data:** Mixat [1] via [sqrk/mixat-tri](https://huggingface.co/datasets/sqrk/mixat-tri), revision `ea2f4bb` (CC BY-NC-SA 4.0); `scripts/prepare_mixat.py` rebuilds it. Per-clip outputs for every system are committed."));

// 3
body.push(H1("3. Methods and implementation"));
body.push(H2("3.1 System pipeline"));
body.push(P("Everything runs on one machine (here, an Apple M4 Max laptop). Full Sight extracts text from the meeting's Word, PDF or PowerPoint files, with Tesseract OCR [9] for scans, and indexes it with multilingual-E5 [5], so an Arabic question can find an English passage. A 4-bit Qwen3-4B model [4] drafts a bilingual agenda linked to its sources. During the meeting, speech is transcribed in a streaming loop that only commits text once it is stable [6], and each committed line is translated into every participant's chosen language. Questions are answered only from retrieved evidence; if nothing relevant is found, the assistant says so instead of guessing. Afterwards it drafts MSA and English summaries with decisions and action items, checks every number against the transcript, and waits for a person to approve the text before producing audio."));
body.push(H2("3.2 Data and preparation"));
body.push(P("I trained and evaluated on Mixat [1], public Emirati–English podcast speech whose transcripts keep English words in Latin script, the way people actually write them. I kept the official split: training audio comes from *The Direction* and test audio from a different podcast, *Think With Hessa*. Preparation removes bracketed annotations, converts audio to 16 kHz mono, and drops empty, very short, over-30-second and duplicate clips. I held out two training episodes as a development set and made every modelling decision on it, so the test set was used once, for this report. Because meetings are long-form, the final recipe joins consecutive utterances into clips of up to 20 seconds."));
body.push(H2("3.3 Adapting the speech model"));
body.push(P("I chose Whisper [2] because it is multilingual, writes mixed scripts and runs locally. Fine-tuned Whisper Small improved a lot, but untrained Whisper Large-v3 Turbo was already as accurate, so I moved to Turbo. With under nine hours of training audio, I froze Turbo's acoustic encoder and trained only the decoder (172 M of 809 M parameters, two epochs, learning rate 1e-5). This keeps what the model knows about sound and teaches it Emirati vocabulary and how to write English terms. Before training I fixed an acceptance rule: a candidate must cut development WER by at least 25% and cut short no more than 4% of transcripts, because a model that drops the end of a sentence can drop an action item. The joined-clip model passed (development WER 75.4% to 52.1%); variants with lower WER but more truncation were rejected (Appendix A)."));
body.push(H2("3.4 Changes from the proposal"));
body.push(P("Turbo replaced Whisper Small, Cohere Transcribe Arabic [7] was added as an outside baseline, and speech synthesis moved from a cloud API to local engines such as OmniVoice [10] to suit the on-premise goal. The recorded meeting set is not finished: three scripted meetings are transcribed by both models, but their references are not yet verified, so I do not score them and measure downstream impact through translation instead. Speaker diarization is built in but not evaluated. Mixat has no MSA label and its test split has no English-only clips, so those WERs are not reported. Caption latency, agenda quality and human ratings need real meetings and annotators, so they move to that study."));

// 4
body.push(H1("4. Evaluation and results"));
body.push(H2("4.1 Is the evaluation data adequate?"));
body.push(P("**Relevance.** As far as I know, Mixat is the only public corpus of natural Emirati speech with English code-switching and verbatim mixed-script transcripts, exactly what breaks generic recognition. **Coverage and size.** I use the whole test set, not a sample: 1,584 clips (5.9 hours, 14 episodes), roughly half Emirati-only and half code-switched, with 2,418 English words and 633 clips containing numbers. Training is small (3,722 clips, 9 hours), hence the frozen encoder. **Quality.** References are human transcripts. Before scoring I lower-case, remove punctuation and fold Arabic spelling variants (such as أ/ا and ة/ه) on both sides, so the score reflects words rather than spelling habits. **Separation.** Training and test come from different podcasts and hosts, and `scripts/check_splits.py` confirms there are no shared episodes, identical audio or identical transcripts across the split. **What it cannot show.** Podcasts are not meetings, and Mixat publishes no speaker IDs, so I cannot prove speaker separation beyond the podcast boundary."));
body.push(H2("4.2 Results"));
body.push(P("Besides word and character error rates, I count English words kept in Latin script, since a translated term is useless for search and citations. Confidence intervals resample whole episodes. To see whether better transcripts matter downstream, I run each system's output through Full Sight's own translation step and compare it, using chrF [3], with the translation of the human transcript."));

body.push(Caption("**Table 1.** Full Mixat test set (1,584 clips), in %. English kept: English words kept in Latin script. Loops: clips with more inserted words than reference words. chrF: translation vs reference."));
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
body.push(P("Fine-tuning helped both model sizes. Whisper Small went from 66.3% to 27.6% WER, mostly because it stopped getting stuck in repetition loops. For Turbo, WER dropped by 7.7 points (95% CI 4.8 to 10.1), with the biggest gain on code-switched speech. The change I care about most is English terms: the base model kept only a quarter of them as spoken, while the adapted model keeps almost three quarters. It also beats Cohere Transcribe Arabic, a dedicated Arabic system, by 7.5 points. The gain carries downstream: translation quality rose by 3.9 chrF points (2.7 to 4.9). Cohere reaches similar translation scores because translation hides its Arabic renderings of English terms, but search and citations need the original terms, so the adapted Turbo fits Full Sight better."));
body.push(H2("4.3 Error analysis"));
body.push(P("Examples were chosen by a fixed rule (largest change first). The biggest wins are clips where the base model looped: one code-switched clip went from 112 errors in 18 words to one, keeping *regulate your nervous system* exactly. Most remaining errors are substitutions, often dialect words spelled differently (e.g. يالسة / يستسوي), plus a few clips that stop early or loop, the failures the acceptance rule screens for (Appendix B). The adaptation also did not hurt English: on AMI [11], EdAcc [12] and LibriSpeech [13] the adapted Large-v3 decoder stays close to or better than the original."));
body.push(H2("4.4 Other components"));
body.push(P("On small development sets (Appendix C), Qwen3-4B answered 94% of 24 document questions with correct citations, matching Gemma 4 26B [8] with under a quarter of the memory. OCR recovers 94% of words on English pages but only 72% on Arabic ones, and a speak-then-transcribe check of the audio summaries gives 7–10% WER, mostly numbers read back as words."));

// 5
body.push(H1("5. Conclusion"));
body.push(P("Full Sight shows that a useful meeting assistant can run entirely on one local machine: agenda, live captions, cited answers and an approved bilingual summary with action items. Adapting Whisper Large-v3 Turbo to Emirati–English speech cut word errors by more than a quarter, kept English terms intact three times as often and made downstream translation measurably better. The missing evidence is from real meetings: next, I will score summaries and action items on them, then add the legal, financial and operational review agents."));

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
