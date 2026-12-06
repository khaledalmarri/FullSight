# Recording pack — 6 pilot meetings (record by 6 Dec)

A small pilot of the evaluation set in [MEETING_EVAL_KIT.md](MEETING_EVAL_KIT.md),
sized for the time left: **6 meetings, 3–5 minutes each, 2–3 speakers**.
It answers the report's research question on real meeting speech: does the
fine-tuned ASR make the summaries more reliable?

## Before you start (10 minutes)

1. Each speaker signs the consent form in MEETING_EVAL_KIT.md §1 (a photo of a
   signed page is fine). Keep forms out of the repository.
2. Speaker codes: **S01** = you (chair), **S02**, **S03** (optional, remote).
   Data files use codes only, never names.
3. Split (fixed now, before any result): **m01, m02 = dev**, **m03–m06 = test**.

## How to record

- Any recorder works: QuickTime (File → New Audio Recording), iPhone Voice
  Memos, or a Teams call recording. Put the laptop or phone in the middle.
- **10 seconds of silence first**, then start.
- **Do not read the lines word for word.** Each line is a cue: say it your own
  way, in the language marked, with natural hesitation and switching. That is
  what is being measured.
- At least two meetings with S03 joining remotely (phone on speaker, or Teams
  through laptop speakers). At least one with light background noise (café, AC,
  TV low). Let people overlap briefly once or twice.
- Save as `data/eval/meetings/m0X/audio.<m4a|wav>` and tell me; I convert,
  transcribe, and draft the reference for you to correct.

Markers: **[EM]** Emirati Arabic · **[MSA]** formal Arabic · **[EN]** English ·
**[CS]** mix Arabic and English freely. **DECISION** / **ACTION** lines must be
said clearly; they are what the summaries are scored on.

---

### m01 — Staff training budget 2027 · dev · S01, S02 · quiet room

1. S01 [EM] opens: today we review the training plan for 2027.
2. S02 [CS] the total training budget is **450,000 dirhams**, mostly for the
   *AI literacy* and *cybersecurity* courses.
3. S01 [EM] asks how many employees; S02: **120 employees** in the first round.
4. S02 [EN] the vendor quoted **2,800 dirhams per person**.
5. **DECISION** S01 [EM]: approve the AI literacy course first; cybersecurity moves to Q2.
6. **ACTION** S02 [CS]: send the course schedule to HR **by 15 January**.
7. **ACTION (no owner, no date)** S01 [EM]: "someone needs to check the room bookings."

### m02 — Permit app launch · dev · S01, S02, S03 (remote) · S03 on speaker

1. S01 [EM] the new permits app: where are we?
2. S03 [EN] (remote) testing is done on iOS; Android has **14 open bugs**.
3. S02 [CS] launch date was **1 February**, maybe it slips.
4. S01 [EM] says **30** users in the pilot, S02 corrects: **no, 300 users** (corrected figure).
5. **DECISION** S01 [MSA]: postpone launch to **15 February**.
6. **ACTION** S03 [EN]: fix the Android bugs **by 5 February**.
7. **ACTION** S02 [EM]: prepare the press release (no deadline).

### m03 — Office relocation · test · S01, S02 · light background noise

1. S01 [EM] the Al Reem office lease ends **end of March**.
2. S02 [CS] two options: Building A **3.2 million dirhams** per year, Building B
   **2.7 million** but further from the metro.
3. S01 [EM] staff survey: **68 percent** prefer near the metro.
4. S02 [EN] moving costs estimated at **180,000 dirhams**.
5. **DECISION** S01 [EM]: go with Building A, negotiate the price.
6. **ACTION** S02 [CS]: request a revised offer from Building A **next Thursday**.
7. **ACTION (no owner)** S01 [EM]: "we should inform the staff early."
8. S02 [EM] mentions the parking: **40 spaces** included.

### m04 — Customer service hours in Ramadan · test · S01, S02, S03 (remote)

1. S01 [MSA] opens formally; agenda is Ramadan working hours.
2. S03 [EM] (remote) call volume drops about **25 percent** in Ramadan.
3. S02 [CS] proposes **9 to 2** in branches, call centre until **10 pm**.
4. S01 [EM] worries about overtime: **12 agents** on the night shift.
5. S02 [EN] overtime budget is **60,000 dirhams** for the month.
6. **DECISION** S01 [EM]: approve 9–2 branches; call centre until 10 pm.
7. **ACTION** S03 [EM]: publish the hours on the website **one week before Ramadan**.
8. **ACTION** S02 [CS]: confirm the night-shift roster (no deadline).

### m05 — Data centre procurement · test · S01, S02 · near/far mic (S02 sits far)

1. S01 [CS] the *RFP* for the data centre closed yesterday, **5 bids**.
2. S02 [EN] two bids are non-compliant with *TDRA data residency*.
3. S01 [EM] the lowest compliant bid is **4.6 million dirhams**; S02 corrects:
   **4.9 million, 4.6 was before VAT** (corrected figure).
4. S02 [CS] contract term **five years**, *SLA* uptime **99.95 percent**.
5. **DECISION** S01 [EM]: shortlist the top **3** compliant bidders.
6. **ACTION** S02 [EN]: schedule technical interviews **by 20 December**.
7. **ACTION (no owner, no date)** S01 [EM]: "legal should review the contract template."

### m06 — National Day event · test · S01, S02, S03 (remote) · two short overlaps

1. S01 [EM] National Day event on **2 December**, the venue is the main hall.
2. S03 [CS] (remote) expecting **350 guests**, catering quote **85,000 dirhams**.
3. S02 [EM] the photographer is booked; the band is not confirmed yet.
4. Overlap: S01 and S02 talk at once about the stage design.
5. **DECISION** S01 [EM]: cancel the band, use a recorded *playlist* instead.
6. **ACTION** S03 [CS]: send invitations **by 20 November**.
7. **ACTION** S02 [EM]: order the flags and decorations (no deadline).

---

## After recording

Tell me when the audio files are in place. I then:
1. convert and transcribe every meeting with the **original** model, and write that
   draft as the starting reference (the weaker model, so any anchoring works
   against the hypothesis);
2. you listen once and correct `reference.jsonl` (about 10 min per meeting);
3. check `facts.json` (pre-filled from these scripts) against what was actually said:
   speakers improvise, so fix any number or owner that changed;
4. run summaries on the human / original / adapted transcripts and produce the
   blinded review sheets for you and one bilingual reviewer.
